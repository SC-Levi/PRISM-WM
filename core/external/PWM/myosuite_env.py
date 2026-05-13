import os
import numpy as np
import torch
import gym
import wandb
from pathlib import Path
from typing import Optional, Dict, Any

# Import MyoSuite tasks
MYOSUITE_TASKS = {
    'myo-reach': 'myoHandReachFixed-v0',
    'myo-reach-hard': 'myoHandReachRandom-v0',
    'myo-pose': 'myoHandPoseFixed-v0',
    'myo-pose-hard': 'myoHandPoseRandom-v0',
    'myo-obj-hold': 'myoHandObjHoldFixed-v0',
    'myo-obj-hold-hard': 'myoHandObjHoldRandom-v0',
    'myo-key-turn': 'myoHandKeyTurnFixed-v0',
    'myo-key-turn-hard': 'myoHandKeyTurnRandom-v0',
    'myo-pen-twirl': 'myoHandPenTwirlFixed-v0',
    'myo-pen-twirl-hard': 'myoHandPenTwirlRandom-v0',
}


class VideoRecorder:
    """Video recorder similar to TD-MPC2's implementation."""
    
    def __init__(self, save_dir: str, fps: int = 15, wandb_log: bool = True):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.wandb_log = wandb_log
        self.frames = []
        self.enabled = False
        
    def init(self, enabled: bool = True):
        """Initialize recording for a new episode."""
        self.frames = []
        self.enabled = enabled
        
    def record(self, frame: np.ndarray):
        """Record a single frame."""
        if self.enabled:
            self.frames.append(frame.copy())
            
    def save(self, step: int, episode_idx: int = 0, key: str = 'videos/eval_video'):
        """Save recorded frames as video."""
        if self.enabled and len(self.frames) > 0:
            frames = np.stack(self.frames)
            
            # Save locally
            video_path = self.save_dir / f'episode_{episode_idx}_step_{step}.mp4'
            self._save_video_file(frames, video_path)
            
            # Log to wandb
            if self.wandb_log and wandb.run is not None:
                wandb.log({
                    key: wandb.Video(
                        frames.transpose(0, 3, 1, 2), 
                        fps=self.fps, 
                        format='mp4'
                    )
                }, step=step)
                
        self.frames = []  # Clear frames after saving
        
    def _save_video_file(self, frames: np.ndarray, path: Path):
        """Save frames as MP4 file using imageio."""
        try:
            import imageio
            imageio.mimsave(str(path), frames, fps=self.fps)
        except ImportError:
            print("Warning: imageio not available, skipping local video save")


class MyoSuiteEnv:
    """MyoSuite environment wrapper compatible with PWM algorithm."""
    
    def __init__(
        self,
        task: str,
        render: bool = False,
        device: str = 'cuda:0',
        num_envs: int = 1,
        episode_length: int = 100,
        obs_type: str = 'state',
        save_video: bool = True,
        video_fps: int = 15,
        video_width: int = 384,
        video_height: int = 384,
        camera_id: str = 'hand_side_inter',
        eval_episodes: int = 10,
        eval_freq: int = 5000,
        logdir: str = 'logs',
        **kwargs
    ):
        # Validate task
        if task not in MYOSUITE_TASKS:
            raise ValueError(f'Unknown task: {task}. Available tasks: {list(MYOSUITE_TASKS.keys())}')
        
        assert obs_type == 'state', 'MyoSuite only supports state observations'
        
        self.task = task
        self.render_mode = render
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.episode_length = episode_length
        self.eval_episodes = eval_episodes
        self.eval_freq = eval_freq
        self.camera_id = camera_id
        
        # Initialize MyoSuite environment
        import myosuite
        self.env = gym.make(MYOSUITE_TASKS[task])
        self.env._max_episode_steps = episode_length
        
        # Environment properties
        self.num_obs = self.env.observation_space.shape[0]
        self.num_actions = self.env.action_space.shape[0]
        self.max_episode_length = episode_length
        
        # Video recording setup
        self.save_video = save_video
        if save_video:
            video_dir = Path(logdir) / 'videos'
            self.video_recorder = VideoRecorder(
                save_dir=video_dir,
                fps=video_fps,
                wandb_log=kwargs.get('video', {}).get('wandb_log', True)
            )
        else:
            self.video_recorder = None
            
        # State tracking
        self.current_step = 0
        self.total_steps = 0
        self.episode_count = 0
        self.is_evaluating = False
        
        print(f"MyoSuite environment initialized:")
        print(f"  Task: {task}")
        print(f"  Observations: {self.num_obs}")
        print(f"  Actions: {self.num_actions}")
        print(f"  Episode length: {episode_length}")
        print(f"  Video recording: {save_video}")
        
    def reset(self) -> torch.Tensor:
        """Reset environment and return initial observation."""
        obs = self.env.reset()
        self.current_step = 0
        
        # Initialize video recording if evaluating
        if self.save_video and self.video_recorder and self.is_evaluating:
            # Only record first episode during evaluation
            should_record = (self.episode_count % self.eval_episodes == 0)
            self.video_recorder.init(enabled=should_record)
            if should_record:
                self.video_recorder.record(self.env.render())
                
        return torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
    
    def step(self, actions: torch.Tensor) -> tuple:
        """Step the environment."""
        # Convert action to numpy
        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()
        if actions.ndim > 1:
            actions = actions.squeeze(0)
            
        obs, reward, done, info = self.env.step(actions)
        self.current_step += 1
        self.total_steps += 1
        
        # Handle episode termination
        if self.current_step >= self.episode_length:
            done = True
            
        # Record video frame if enabled
        if self.save_video and self.video_recorder and self.is_evaluating:
            self.video_recorder.record(self.env.render())
            
        # Convert to tensors
        obs = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        reward = torch.tensor(reward, dtype=torch.float32, device=self.device).unsqueeze(0)
        done = torch.tensor(done, dtype=torch.bool, device=self.device).unsqueeze(0)
        
        # Add success information
        info['success'] = info.get('solved', False)
        
        return obs, reward, done, info
    
    def render(self) -> np.ndarray:
        """Render environment and return RGB array."""
        return self.env.sim.renderer.render_offscreen(
            width=384, height=384, camera_id=self.camera_id
        ).copy()
    
    def evaluate(self, agent, num_episodes: Optional[int] = None) -> Dict[str, float]:
        """Evaluate agent and optionally record video."""
        if num_episodes is None:
            num_episodes = self.eval_episodes
            
        self.is_evaluating = True
        episode_rewards = []
        episode_successes = []
        
        for episode_idx in range(num_episodes):
            obs = self.reset()
            episode_reward = 0.0
            done = False
            
            while not done:
                with torch.no_grad():
                    action = agent.act(obs, deterministic=True)
                obs, reward, done, info = self.step(action)
                episode_reward += reward.item()
                
            episode_rewards.append(episode_reward)
            episode_successes.append(float(info.get('success', False)))
            
            # Save video for first episode
            if (self.save_video and self.video_recorder and 
                episode_idx == 0 and len(self.video_recorder.frames) > 0):
                self.video_recorder.save(
                    step=self.total_steps,
                    episode_idx=episode_idx
                )
            
            self.episode_count += 1
            
        self.is_evaluating = False
        
        return {
            'episode_reward': np.mean(episode_rewards),
            'episode_success': np.mean(episode_successes),
            'episode_reward_std': np.std(episode_rewards),
            'episode_success_std': np.std(episode_successes),
        }
    
    def get_obs_shape(self) -> tuple:
        """Get observation shape."""
        return (self.num_obs,)
    
    def get_action_shape(self) -> tuple:
        """Get action shape."""
        return (self.num_actions,)
    
    def close(self):
        """Close the environment."""
        if hasattr(self.env, 'close'):
            self.env.close() 