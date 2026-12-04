import cv2
import os, sys
import argparse
import torch, numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from buffer import OrthoTransitionBuffer
from models import LinearProjector, _get_wan_latent_stats
from data_rollout import get_registries, collect_all_envs_rollouts, _skip_intro, _camera_state
from models import encode_views_to_latents, decode_latents_to_views
from flow import train_ortho_flow_step, train_ortho_trajectory_step, predict_next_view_latents
from utils import _build_registry, _build_heldout_registry, set_seed, _psnr, load_model, compose_player_prompts, _annotate_frame_pose

import contextlib
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from datetime import datetime, timedelta
from utils import is_main

local_rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(local_rank)
device = f"cuda:{local_rank}"
IMG_H, IMG_W = 256, 256

def add_diffusion_noise(x, tau, mu=None, sigma=None):
    noise = torch.randn_like(x)
    if mu is not None and sigma is not None:
        noise = mu + sigma * noise

    x_t = (1.0 - tau) * x + tau * noise
    return noise, x_t

def add_spectral_noise(x, tau, mu=None, sigma=None, cutoff=0.5):
    """
    Two-band Fourier flow (K-Flow style) over the spatial (h, w) frequencies of x (B, C, V, h, w).
    The high band goes linearly from data to noise over tau in (0, 0.5], the low band over (0.5, 1].
    Sampling (tau 1 -> 0) therefore builds the low band first, then the high band. At tau = 1, x_t is pure noise,
    so predict_next_view_latents is unchanged. Returns noise, x_t and the target velocity d x_t / d tau.
    Linear ramps keep the velocity constant inside each band, so Euler steps on an evenly spaced schedule with an even
    number of steps (shift = 1, e.g. 8) land exactly on the band boundary.
    """
    noise = torch.randn_like(x, dtype=torch.float32)
    if mu is not None and sigma is not None:
        noise = mu + sigma * noise

    h, w = x.shape[-2:]
    fy = torch.fft.fftfreq(h, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(w, device=x.device)[None, :]
    low_band = ((fy ** 2 + fx ** 2).sqrt() / (0.5 * 2 ** 0.5) < cutoff).float()   # radius: 0 = DC, 1 = highest frequency

    start = 0.5 * low_band                                               # high band: (0, 0.5], low band: (0.5, 1]
    alpha = ((tau - start) / 0.5).clamp(0, 1)                            # noise level of each band
    dalpha = ((tau > start) & (tau <= start + 0.5)).float() / 0.5        # d alpha / d tau, zero outside the band's window

    X0 = torch.fft.rfft2(x.float(), norm="ortho")
    E = torch.fft.rfft2(noise, norm="ortho")
    x_t = torch.fft.irfft2((1 - alpha) * X0 + alpha * E, s=(h, w), norm="ortho")
    target_velocity = torch.fft.irfft2(dalpha * (E - X0), s=(h, w), norm="ortho")
    return noise, x_t.to(x.dtype), target_velocity.to(x.dtype)

def estimate_residual_scale(buffer, vae, n_batches=8, batch_size=16):
    """RMS of z_{t+1} - z_t over random FPV transitions in the buffer, averaged across ranks."""
    sq = torch.zeros((), device=device)
    for _ in range(n_batches):
        v_t, v_next, *_ = buffer.sample_trajectory_batch(batch_size=batch_size, seq_len=1)
        delta = encode_views_to_latents(vae, v_next[0][:, -1:]).float() - encode_views_to_latents(vae, v_t[:, -1:]).float()
        sq += delta.pow(2).mean() / n_batches
    dist.all_reduce(sq, op=dist.ReduceOp.AVG)
    return sq.sqrt().item()

@torch.no_grad()
def validate_fpv(model, vae, text_encoder, tokenizer, env, agent, env_name, rollout_steps, steps, shift, seed, camera_pose="Right", use_memory=True, residual_scale=None):
    """
    Autoregressive rollout: Model only sees its own predictions after frame 0 (live env, same protocol as validation.py)
    """
    model.eval()
    obs, _ = env.reset(seed=seed)
    obs = _skip_intro(env, env_name, obs)
    env.action_space.seed(seed)

    img_top, im_rear, im_side, im_fpv = env.render(camera_pose="Center")
    views = np.stack([cv2.resize(x, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1) for x in [img_top, im_side, im_rear, im_fpv]])
    views_t = torch.from_numpy(views).float().unsqueeze(0).to(device) / 127.5 - 1.0 # (1, 4, 3, H, W)
    curr_latents = encode_views_to_latents(vae, views_t[:, -1:], out_dtype=model.dtype)
    gt_frames, pred_frames = [], []

    if use_memory:
        memory = [curr_latents]

    memory_latents = curr_latents[:, :, :0]
    prev_latents = curr_latents

    for s in range(rollout_steps):
        action = agent.predict(obs, deterministic=True)[0] if hasattr(agent, "predict") else env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        next_top, next_rear, next_side, next_fpv = env.render(camera_pose=camera_pose)

        prompts_s = compose_player_prompts([np.atleast_1d(np.asarray(action, dtype=np.float32))], env_name=env_name, camera_pose=_camera_state(env, camera_pose))
        
        if use_memory:
            memory_latents = torch.cat(memory, dim=2)

        text_inputs = tokenizer(prompts_s, padding="max_length", max_length=128, truncation=True, return_tensors="pt").to(text_encoder.device)
        emb = text_encoder(**text_inputs).last_hidden_state.to(device=device, dtype=model.dtype)

        if residual_scale is not None:
            stats = torch.cat([curr_latents, prev_latents], dim=1).float()
            mu = stats.mean(dim=(1, 2, 3, 4), keepdim=True)
            std = stats.std(dim=(1, 2, 3, 4), keepdim=True)
            pred = predict_next_view_latents(model, curr_latents, emb, memory_latents=memory_latents, steps=steps, shift=shift, noise_mu=mu, noise_std=std)
            prev_latents = curr_latents
            curr_latents = (curr_latents.float() + residual_scale * pred.float()).to(pred.dtype)
        else:
            curr_latents = predict_next_view_latents(model, curr_latents, emb, memory_latents=memory_latents, steps=steps, shift=shift)

        pred = decode_latents_to_views(vae, curr_latents)[:, 0].float() #images
        gt = torch.from_numpy(cv2.resize(next_fpv, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)).float().unsqueeze(0).to(device) / 255.0

        pred_frames.append(pred)
        gt_frames.append(gt)
        
        if use_memory:
            memory.append(curr_latents)
            memory = memory[-8:]

        if terminated or truncated:
            break

    env.close()
    gt_video, pred_video = torch.stack(gt_frames, dim=1).cpu(), torch.stack(pred_frames, dim=1).cpu()
    return _psnr(pred_video, gt_video), gt_video, pred_video


def main(args):
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    rank, world_size = dist.get_rank(), dist.get_world_size()
    set_seed(args.seed + rank)

    # 1. Build Envs and Buffer
    if args.hifi:
        registry, heldout_registry = get_registries(args.hifi)
    else:
        registry = _build_registry()
        heldout_registry =  _build_heldout_registry(obstacles=False)

    reg_dict = dict(registry + heldout_registry)
    buffer = OrthoTransitionBuffer(
            capacity=args.rollout_length * min(args.num_envs, len(registry)), 
            img_h=IMG_H, 
            img_w=IMG_W, 
            max_action_len=8
    )

    # Use cache if exists
    cache_dir = (f"./buffer_cache/s{args.seed}_c{args.seed + rank}_r{rank}"
                f"_e{args.num_envs}_n{args.rollout_length}_{IMG_H}px{'_hifi' if args.hifi else ''}")

    cached = os.path.exists(os.path.join(cache_dir, "meta.pkl"))
    print(cache_dir)

    active_envs, agents = ([], {}) if cached else collect_all_envs_rollouts(
        registry, buffer, rollout_steps=args.rollout_length, num_envs=args.num_envs, seed=args.seed + rank,
        device=device,
    )
    if cached:
        buffer.load(cache_dir)
        if is_main():
            print(f"[INFO] Loaded cached rollouts from {cache_dir} ({buffer.size} transitions)")
    else:
        buffer.save(cache_dir)

    # 2. Instantiate Model and LoRA
    model, vae, text_encoder, tokenizer = load_model(model_id=args.model_id, lora_rank=args.lora_rank)
    ddp_model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)

    args.residual_scale = estimate_residual_scale(buffer, vae)
    if is_main(): print(f"[INFO] residual_scale = {args.residual_scale:.4f}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-5,
    )

    total_steps = args.epochs * args.steps_per_epoch
    warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=200)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - 200, eta_min=args.lr * 0.1)
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[200])

    run_name = f"main_fourier_{'memory_simple' if args.use_memory else 'no_mem'}{'prior_residual' if args.residual else ''}{'_hifi' if args.hifi else ''}_s{args.seed}"
    log_dir = f"./runs/{run_name}"
    ckpt_dir = f"./checkpoints/{run_name}"

    writer = None
    if is_main():
        writer = SummaryWriter(log_dir=log_dir)
        writer.add_text(
                "hyperparameters",
                "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
            )
        print(f"TensorBoard logging to: {log_dir}")
    
    VAL_ENVS = ["Parkour Runner", "Lunar Lander", "MultiCar Racing"]

    # ===============================
    # 3. Main Diffusion Training loop
    # ===============================
    
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        progress = epoch / max(1, args.epochs - 1)
        curr_self_forcing_prob = args.self_forcing_prob * min(1.0, progress * 1.5)

        pbar = tqdm(range(args.steps_per_epoch), desc=f"Epoch {epoch+1}/{args.epochs} (Self-pred Prob.={curr_self_forcing_prob:.2f})", disable=not is_main())

        for _ in pbar:
            views_t, views_next_seq, actions_seq, env_names_seq, camera_poses_seq = buffer.sample_trajectory_batch(
                    batch_size=args.batch_size,
                    seq_len=args.train_seq_len,
                )

            # Take only the main FPV
            views_t = views_t[:,-1 : :]
            views_next_seq = [v[:,-1 : :] for v in views_next_seq]
            
            total_loss = 0.0
            avg_per_view = [0.0] * views_t.shape[1]
            curr_latents = encode_views_to_latents(vae, views_t, out_dtype=model.dtype)
            
            memory = [curr_latents] # Temp Simplest memory (No 3D)
            prev_latents = curr_latents

            # So pass the images into VAE to extract their latents, then build prompt
            for s in range(args.train_seq_len): # Unroll each sample in the training sequence

                target_latents = encode_views_to_latents(vae, views_next_seq[s], out_dtype=model.dtype)
                b, c, num_views, h, w = target_latents.shape

                # Build prompt then tokenize
                prompts_s = compose_player_prompts(
                            actions_seq[s],
                            env_name=env_names_seq[s],
                            camera_pose=camera_poses_seq[s],
                        )

                text_inputs = tokenizer( prompts_s, padding="max_length", max_length=128, truncation=True, return_tensors="pt").to(text_encoder.device)
                prompt_embeds = text_encoder(**text_inputs).last_hidden_state.to(device=device, dtype=model.dtype)
                is_last_step = (s == args.train_seq_len - 1)

                tau = torch.rand(b, 1, 1, 1, 1, device=device)   # uniform, so both bands are trained equally (K-Flow)
                ctx_lvl = torch.rand((b, 1, 1, 1, 1), device=device, dtype=torch.float32) * args.ctx_noise_max

                # 5. Add two-band Fourier noise to the target and compute its GT velocity d x_t / d tau
                _, cond_latents_t = add_diffusion_noise(curr_latents, ctx_lvl)
                if args.residual:
                    x0 = (target_latents - curr_latents)/args.residual_scale

                    # Simple running mu and sigma
                    stats = torch.cat([curr_latents, prev_latents], dim=1).float()
                    mu = stats.mean(dim=(1, 2, 3, 4), keepdim=True).to(curr_latents.dtype)
                    std = stats.std(dim=(1, 2, 3, 4), keepdim=True).to(curr_latents.dtype)

                    noise, noisy_target_latents, target_velocity = add_spectral_noise(x0, tau, mu, std, cutoff=args.fourier_cutoff)
                else:
                    noise, noisy_target_latents, target_velocity = add_spectral_noise(target_latents, tau, cutoff=args.fourier_cutoff)

                # Memory
                if args.use_memory:
                    memory_latents = torch.cat(memory, dim=2)
                else:
                    memory_latents = curr_latents[:, :, :0]

                _, memory_latents_t = add_diffusion_noise(memory_latents, ctx_lvl)
                combined_latents = torch.cat([cond_latents_t, memory_latents_t, noisy_target_latents], dim=2).to(model.dtype)

                # 6. Forward pass
                timesteps = (tau.flatten() * 1000.0).to(dtype=model.dtype)
                sync_ddp = ddp_model.no_sync() if not is_last_step else contextlib.nullcontext()
                with sync_ddp:
                    model_pred =  ddp_model(
                        hidden_states=combined_latents,
                        timestep=timesteps,
                        encoder_hidden_states=prompt_embeds,
                    ).sample

                    pred_velocity = model_pred[:, :, -num_views:] # Input [ cond_t | memory | noisy target ]

                    per_view_losses = [
                        F.mse_loss(pred_velocity[:, :, idx], target_velocity[:, :, idx])
                        for idx in range(num_views)
                    ]
                    loss = sum(per_view_losses)
                    scaled_loss = loss / float(args.train_seq_len)
                    scaled_loss.backward()
                total_loss += scaled_loss.item()
                
                for v_idx in range(num_views):
                    avg_per_view[v_idx] += per_view_losses[v_idx].item() / float(args.train_seq_len)

                # 7. Self-forcing step, basically run inference during training and feed its own pred autoregressively
                if not is_last_step:
                    sf_flag = torch.rand(b, device=curr_latents.device) < curr_self_forcing_prob
                    pred_latents = target_latents.clone()
                    if sf_flag.any():
                        with torch.no_grad():
                            out = predict_next_view_latents(
                                model, curr_latents[sf_flag], prompt_embeds[sf_flag], memory_latents=memory_latents[sf_flag], steps=args.diffusion_steps, shift=args.shift,
                                noise_mu=mu[sf_flag] if args.residual else None, noise_std=std[sf_flag] if args.residual else None)
                            pred_latents[sf_flag] = (curr_latents[sf_flag].float() + args.residual_scale * out.float()).to(out.dtype) if args.residual else out
                    curr_latents = pred_latents

                memory.append(curr_latents) # Using simplest memory
                memory = memory[-8:]
                prev_latents = curr_latents

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            stats = torch.tensor([total_loss] + avg_per_view, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.AVG)
            total_loss, avg_per_view = stats[0].item(), stats[1:].tolist()

            env_summary = "+".join(list(dict.fromkeys(env_names_seq[0]))[:2])
            pbar.set_postfix({
                    "Loss": f"{total_loss:.3f}",
                    "FPV": f"{per_view_losses[-1]:.3f}",
                    "Envs": env_summary,
                })

            # Logging
            global_step += 1
            if is_main():
                loss_unit = args.residual_scale ** 2 if args.residual else 1.0   # latent units
                writer.add_scalar("Train/Loss", total_loss * loss_unit, global_step)
                writer.add_scalar("Train/LR", scheduler.get_last_lr()[0], global_step)
                writer.add_scalar("Train/SelfForcingProb", curr_self_forcing_prob, global_step)
                writer.add_scalar("Train/Loss_3D_FPV", float(avg_per_view[0]) * loss_unit, global_step)

        # Validation across VAL_ENVS
        if (epoch + 1) % args.eval_every == 0 and is_main():
            model.eval()
            print(f"\n[VALIDATION] Running autoregressive video rollouts for Epoch {epoch + 1}")

            for env_name in VAL_ENVS:
                env, agent = reg_dict[env_name](), agents.get(env_name, agents.get("Bipedal Walker"))

                # Next Validation Autoregressive rollouts
                clean_tag = env_name.replace(" ", "_").lower()
                psnr, gt_video, pred_video = validate_fpv(
                    model, vae, text_encoder, tokenizer,
                    env, agent, env_name,
                    args.rollout_video_steps,
                    steps=args.diffusion_steps,
                    shift=args.shift,
                    seed=args.seed + 1000,
                    camera_pose="Center",
                    use_memory=args.use_memory,
                    residual_scale=args.residual_scale if args.residual else None
                )
                vid_fpv_vis = torch.stack([_annotate_frame_pose(f, "Center") for f in pred_video[0]]).unsqueeze(0) # Camera pose overaly
                vid_gt_fpv_vis = torch.stack([_annotate_frame_pose(f, "Center") for f in gt_video[0]]).unsqueeze(0)

                writer.add_scalar(f"Validation/{clean_tag}/PSNR/FPV", psnr, epoch + 1)
                print(f"  [Epoch {epoch + 1}] [{env_name}] Autoregressive Video PSNR: FPV: {psnr:.2f}dB")
                writer.add_video(f"Test/{clean_tag}/FPV", vid_fpv_vis, epoch + 1, fps=args.video_fps)
                if args.log_gt:
                    writer.add_video(f"GT/{clean_tag}/FPV", vid_gt_fpv_vis, epoch + 1, fps=args.video_fps)

            model.save_pretrained(os.path.join(ckpt_dir, f"epoch_{epoch+1}"))

        # Keep ranks in step while rank 0 validates / saves
        dist.barrier()

    if is_main():
        print("Ending Training")
        model.save_pretrained(os.path.join(ckpt_dir, "final"))
        writer.close()

    dist.barrier()
    dist.destroy_process_group()

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Wan2.1 with LoRA across multiple Single Game Views (DDP)")
    parser.add_argument("--rollout_length", type=int, default=4096, help="PPO Rollout steps per environment, collected independently on each rank")
    parser.add_argument("--model_id", type=str, default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", help="HuggingFace model ID")
    parser.add_argument("--lora_rank", type=int, default=64, help="LoRA rank dimension")
    parser.add_argument("--batch_size", type=int, default=16, help="Per-GPU batch size (effective batch = batch_size * world_size)")
    parser.add_argument("--train_seq_len", type=int, default=16, help="Contiguous trajectory steps unrolled per training update")
    parser.add_argument("--self_forcing_prob", type=float, default=0.5, help="Max prob of using self-predicted latents onto next trajectory step")
    parser.add_argument("--ctx_noise_max", type=float, default=0.15, help="Max Gaussian noise added to conditioning context latents to prevent drift")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--steps_per_epoch", type=int, default=200, help="Training steps per epoch")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for LoRA parameters")
    parser.add_argument("--eval_every", type=int, default=1, help="Generate and evaluate views every N epochs")
    parser.add_argument("--diffusion_steps", type=int, default=8, help="Number of Euler flow matching sampling steps per frame")
    parser.add_argument("--rollout_video_steps", type=int, default=16, help="Autoregressive rollout steps for validation videos")
    parser.add_argument("--video_fps", type=int, default=15, help="FPS for TensorBoard video logging")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--num_envs", type=int, default=1, help="Number of training envs")
    parser.add_argument("--hifi", action="store_true", default=False, help="Render with the Godot hi-fi envs")
    parser.add_argument("--shift", type=int, default=1, help="Sampler timestep shift; 1 = evenly spaced, so both Fourier bands get half the steps")
    parser.add_argument("--fourier_cutoff", type=float, default=0.5, help="Frequency radius splitting the low and high band (0 = DC, 1 = highest)")
    parser.add_argument("--use_memory", action="store_true", default=False, help="Condition on the memory 3D latents (lifted Top/Side/Rear + depth of frame t)")
    parser.add_argument("--log_gt", action="store_true", help="Also log the ground-truth validation videos (identical every epoch)")
    parser.add_argument("--residual", action="store_true", help="Residual flow: noise endpoint = previous frame + eps")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    main(args)