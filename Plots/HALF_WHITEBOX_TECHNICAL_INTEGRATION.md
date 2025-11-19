# Technical Integration: Half WhiteBox into DEX+BlackDROPS

## Overview

This document provides a detailed technical explanation of how the Half WhiteBox algorithm integrates into the DEX+BlackDROPS framework, covering object-oriented design patterns, method overriding, data flow, and component interactions.

---

## 1. Object-Oriented Architecture

### 1.1 Inheritance Hierarchy

```
BaseAgent (Abstract Base Class)
    │
    ├── DDPG (Deep Deterministic Policy Gradient)
    │       │
    │       └── DDPGBC (DDPG + Behavior Cloning)
    │               │
    │               └── DEX (Demonstration-guided Exploration)
    │                       │
    │                       └── DEXBlackDROPS (DEX + Uncertainty Exploration)
    │                               │
    │                               └── DEXBlackDROPSWhiteBox (Final Hybrid)
```

### 1.2 Class Structure

```python
class DEXBlackDROPSWhiteBox(DEXBlackDROPS):
    """
    Technical Design Pattern: Inheritance with Composition
    
    - Inherits: All methods and attributes from DEXBlackDROPS
    - Composes: PhysicsGuidance and TaskPhysics modules
    - Overrides: Critical methods for action selection and training
    """
    
    def __init__(self, env_params, sampler, agent_cfg):
        # 1. Call parent constructor (initializes DEX + BlackDROPS)
        super().__init__(env_params, sampler, agent_cfg)
        
        # 2. Initialize WhiteBox components (composition pattern)
        self.physics_guidance = PhysicsGuidance(...)
        self.task_physics = NeedlePickPhysics(...)
        
        # 3. Add WhiteBox-specific state
        self.whitebox_stats = {...}
        self.use_phased_training = ...
```

**Key Technical Concepts:**
- **Inheritance**: Reuses all DEX and BlackDROPS functionality
- **Composition**: Adds physics modules as separate components
- **Polymorphism**: Overrides methods while maintaining interface compatibility

---

## 2. Method Overriding and Extension Points

### 2.1 Action Selection Pipeline

#### Original DEX+BlackDROPS Flow:
```python
# In DEXBlackDROPS.get_action()
def get_action(self, state, noise=False):
    # 1. Preprocess state (observation + goal)
    o, g = state['observation'], state['desired_goal']
    input_tensor = self._preproc_inputs(o, g)
    
    # 2. Forward pass through actor network
    action = self.actor(input_tensor).cpu().data.numpy().flatten()
    
    # 3. Add exploration noise (if training)
    if noise:
        action += self.max_action * self.noise_eps * np.random.randn(...)
    
    # 4. Clip to action bounds
    action = np.clip(action, -self.max_action, self.max_action)
    
    return action
```

#### Extended WhiteBox Flow:
```python
# In DEXBlackDROPSWhiteBox.get_action()
def get_action(self, state, noise=False):
    # STEP 1: Get base action from parent (DEX+BlackDROPS)
    action = super().get_action(state, noise)
    
    # STEP 2: Apply phased training logic (conditional uncertainty)
    if self.use_phased_training:
        original_use_uncertainty = self.use_uncertainty
        self.use_uncertainty = self._should_use_uncertainty()
        action = super().get_action(state, noise)  # Re-get with adjusted uncertainty
        self.use_uncertainty = original_use_uncertainty
    
    # STEP 3: WhiteBox validation (if enabled)
    if self._should_use_whitebox() and self.physics_guidance is not None:
        # Extract state representation
        obs = state.get('observation', np.array([]))
        goal = state.get('desired_goal', np.array([]))
        state_array = obs if len(obs) > 0 else goal
        
        # STEP 3a: Physics validation
        is_valid, corrected_action, violation_info = \
            self.physics_guidance.validate_action(state_array, action)
        
        # STEP 3b: Task-specific validation
        if self.task_physics is not None:
            task_valid, task_corrected, task_info = \
                self.task_physics.validate_task_action(
                    state_array, corrected_action, goal
                )
            if not task_valid:
                corrected_action = task_corrected
        
        # STEP 3c: Apply correction if needed
        if not is_valid:
            action = corrected_action
            self.whitebox_stats['n_physics_corrected'] += 1
    
    return action
```

**Technical Details:**
- **Method Overriding**: Completely replaces parent's `get_action()` while calling it via `super()`
- **Decorator Pattern**: Wraps parent functionality with additional validation layer
- **State Extraction**: Converts state dictionary to numpy array for physics processing
- **Fail-Safe**: If validation fails, original action is returned

---

## 3. Physics Validation Algorithm

### 3.1 Workspace Constraint Validation

```python
def validate_action(self, current_state: np.ndarray, action: np.ndarray):
    """
    Technical Algorithm:
    
    1. State Preprocessing:
       - Extract robot position from state (first 3 dimensions)
       - Handle scaled/unscaled coordinate systems
       - Detect coordinate system (scaled by factor of 5 for NeedlePick)
    
    2. Coordinate Transformation:
       - Unscale position: pos_unscaled = pos_scaled / 5.0
       - Convert action to unscaled delta: delta = action[:3] * 0.01
       - Compute next position: next_pos = current_pos + delta
    
    3. Constraint Checking:
       - Workspace bounds: Check if next_pos within [x_min, x_max], [y_min, y_max], [z_min, z_max]
       - Magnitude limits: Check if ||delta|| < max_step_size
       - Violation threshold: Only correct if violation > threshold (lenient)
    
    4. Action Correction:
       - Project to workspace: Use L2 projection to nearest valid point
       - Clip magnitude: Scale down if exceeds max_step_size
       - Convert back to action space: action_corrected = delta_corrected / 0.01
    """
    
    # Extract position (handles scaled coordinates)
    current_pos = current_state[:3]
    if np.any(np.abs(current_pos) > 1.0):
        current_pos_unscaled = current_pos / 5.0  # Unscale
        action_unscaled = action.copy()
        action_unscaled[:3] = action[:3] * 0.01   # Convert to unscaled delta
    else:
        current_pos_unscaled = current_pos
        action_unscaled = action
    
    # Compute next position
    next_pos_unscaled = current_pos_unscaled[:3] + action_unscaled[:3]
    
    # Check workspace bounds
    workspace_limits = self.kinematics.workspace_limits  # Shape: [3, 2]
    distance_out_of_bounds = np.maximum(
        np.maximum(0, workspace_limits[:, 0] - next_pos_unscaled),
        np.maximum(0, next_pos_unscaled - workspace_limits[:, 1])
    )
    
    # Only correct if significant violation
    if np.any(distance_out_of_bounds > self.violation_threshold):
        # L2 projection to workspace
        corrected_pos = np.clip(
            next_pos_unscaled,
            workspace_limits[:, 0],
            workspace_limits[:, 1]
        )
        corrected_delta = corrected_pos - current_pos_unscaled[:3]
        
        # Convert back to action space
        corrected_action = action.copy()
        corrected_action[:3] = corrected_delta / 0.01
        corrected_action[:3] = np.clip(corrected_action[:3], -1.0, 1.0)
        
        return False, corrected_action, {'workspace_violation': True}
    
    return True, action, {}
```

**Key Technical Concepts:**
- **Coordinate System Handling**: Manages scaled/unscaled transformations
- **L2 Projection**: Projects invalid points to nearest valid point in workspace
- **Threshold-Based Correction**: Only intervenes for significant violations (lenient design)
- **Action Space Conversion**: Converts between physics space and RL action space

---

## 4. Integration into Training Loop

### 4.1 Critic Update Integration

```python
def update_critic(self, obs, action, reward, next_obs, next_obs_demo, next_action_demo):
    """
    Technical Flow:
    
    1. Call parent update_critic (DEX+BlackDROPS logic)
       - Computes target Q-values with uncertainty bonus
       - Updates critic network
       - Returns metrics
    
    2. WhiteBox Integration (optional):
       - Update physics guidance with current training step
       - Physics penalties can be added to target Q (if configured)
       - Statistics tracking for monitoring
    """
    
    # Phase-aware uncertainty (for phased training)
    if self.use_phased_training:
        original_use_uncertainty = self.use_uncertainty
        self.use_uncertainty = self._should_use_uncertainty()
    
    # Call parent (DEX+BlackDROPS critic update)
    metrics = super().update_critic(obs, action, reward, next_obs, next_obs_demo, next_action_demo)
    
    # Restore uncertainty setting
    if self.use_phased_training:
        self.use_uncertainty = original_use_uncertainty
    
    # WhiteBox integration
    if self._should_use_whitebox() and self.physics_guidance is not None:
        # Update physics guidance with current step count
        self.physics_guidance.set_update_count(self.n_uncertainty_updates)
        # Physics weight annealing happens here
    
    return metrics
```

**Technical Details:**
- **Template Method Pattern**: Extends parent method while preserving its core logic
- **State Management**: Temporarily modifies `use_uncertainty` for phased training
- **Step Count Tracking**: Updates physics guidance with current training step for annealing

### 4.2 Actor Update Integration

```python
def update_actor(self, obs, obs_demo, action_demo):
    """
    Technical Flow:
    
    1. Call parent update_actor (DEX+BlackDROPS logic)
       - Computes actor loss with demo guidance
       - Updates actor network
    
    2. WhiteBox Integration (optional):
       - Physics constraint penalties can be added to loss
       - Currently minimal (physics acts at action level, not loss level)
    """
    
    # Phase-aware uncertainty
    if self.use_phased_training:
        original_use_uncertainty = self.use_uncertainty
        self.use_uncertainty = self._should_use_uncertainty()
    
    # Call parent (DEX+BlackDROPS actor update)
    metrics = super().update_actor(obs, obs_demo, action_demo)
    
    # Restore uncertainty setting
    if self.use_phased_training:
        self.use_uncertainty = original_use_uncertainty
    
    return metrics
```

**Note**: Physics primarily acts at the action level (validation/correction), not at the loss level, keeping the integration non-intrusive.

---

## 5. Phased Training Mechanism

### 5.1 Phase Detection Logic

```python
def _should_use_whitebox(self):
    """
    Technical Implementation:
    
    Phase-based conditional activation using episode counter.
    
    Algorithm:
    - Phase 1 (0 <= episode < phase1_end): WhiteBox DISABLED
    - Phase 2 (phase1_end <= episode < phase2_end): WhiteBox ENABLED
    - Phase 3 (episode >= phase2_end): WhiteBox ENABLED (with reduced weight)
    
    Rationale:
    - Early phase: Allow pure exploration without physics constraints
    - Mid phase: Add physics guidance for refinement
    - Late phase: Minimal physics (policy is well-learned)
    """
    if not self.use_phased_training:
        return self.use_whitebox
    
    if self.current_episode < self.phase1_end_episode:
        return False  # Phase 1: Disabled
    return True  # Phase 2+: Enabled

def _should_use_uncertainty(self):
    """
    Uncertainty exploration schedule:
    
    - Phase 1: ENABLED (exploration)
    - Phase 2: DISABLED (exploitation with physics)
    - Phase 3: Configurable (fine-tuning)
    """
    if not self.use_phased_training:
        return self.use_uncertainty
    
    if self.current_episode < self.phase1_end_episode:
        return True  # Phase 1: Exploration
    if self.current_episode < self.phase2_end_episode:
        return False  # Phase 2: Exploitation
    return self.phased_training.get('phase3_enable_uncertainty', False)
```

**Technical Concepts:**
- **State Machine Pattern**: Phases are states with transitions based on episode count
- **Conditional Activation**: Components are enabled/disabled based on training phase
- **Episode Tracking**: `current_episode` is updated via `set_current_episode()` from trainer

---

## 6. Adaptive Weight Scheduling

### 6.1 Physics Weight Annealing

```python
def _current_physics_weight(self) -> float:
    """
    Technical Algorithm:
    
    Multi-factor annealing schedule:
    
    1. Base Annealing (time-based):
       - Before physics_anneal_start: Full weight (physics_weight)
       - Between start and end: Linear interpolation
       - After physics_anneal_end: Zero weight
    
    2. Adaptive Reduction (performance-based):
       - If adaptive_physics_weight enabled:
         - Low performance (SR < 50%): Full weight
         - Medium performance (50% <= SR < 90%): Linear interpolation
         - High performance (SR >= 90%): Minimum weight
    
    3. Combined Weight:
       final_weight = base_weight * adaptive_factor
       final_weight = max(final_weight, physics_weight_min)
    """
    
    # Base annealing (time-based)
    if self.n_updates <= self.physics_anneal_start:
        base_weight = self.physics_weight
    elif self.n_updates >= self.physics_anneal_end:
        base_weight = 0.0
    else:
        ratio = (self.n_updates - self.physics_anneal_start) / \
                (self.physics_anneal_end - self.physics_anneal_start)
        base_weight = (1 - ratio) * self.physics_weight
    
    # Adaptive reduction (performance-based)
    if self.adaptive_physics_weight and base_weight > 0:
        if self.current_eval_sr >= 0.90:
            adaptive_factor = self.physics_weight_min / self.physics_weight
        elif self.current_eval_sr >= 0.50:
            adaptive_factor = 1.0 - (self.current_eval_sr - 0.50) / 0.40 * \
                            (1.0 - self.physics_weight_min / self.physics_weight)
        else:
            adaptive_factor = 1.0
        
        base_weight = base_weight * adaptive_factor
        base_weight = max(base_weight, self.physics_weight_min)
    
    return base_weight
```

**Technical Concepts:**
- **Multi-Factor Scheduling**: Combines time-based and performance-based annealing
- **Linear Interpolation**: Smooth transitions between weight values
- **Clamping**: Ensures weight stays within bounds [min_weight, max_weight]

---

## 7. Task-Specific Physics Integration

### 7.1 Dynamic Module Loading

```python
def __init__(self, env_params, sampler, agent_cfg):
    # ... initialization code ...
    
    # Task detection and module loading
    task_name = agent_cfg.task_name.lower()
    task_physics_cfg = self.whitebox_cfg.task_physics
    
    # Factory pattern for task-specific physics
    if 'needle' in task_name and 'pick' in task_name:
        self.task_physics = NeedlePickPhysics(
            task_physics_cfg.get('needle_pick', {})
        )
    elif 'peg' in task_name and 'transfer' in task_name:
        self.task_physics = PegTransferPhysics(
            task_physics_cfg.get('peg_transfer', {})
        )
    elif 'gauze' in task_name or 'tissue' in task_name:
        self.task_physics = TissueManipulationPhysics(
            task_physics_cfg.get('tissue_manipulation', {})
        )
    else:
        self.task_physics = None
```

**Technical Concepts:**
- **Factory Pattern**: Dynamically instantiates appropriate physics module
- **Strategy Pattern**: Each task has its own physics validation strategy
- **Configuration-Driven**: Task-specific parameters loaded from config

### 7.2 Task-Specific Validation Chain

```python
# In get_action()
# Step 1: General physics validation
is_valid, corrected_action, violation_info = \
    self.physics_guidance.validate_action(state_array, action)

# Step 2: Task-specific validation (if available)
if self.task_physics is not None and self.task_physics.enabled:
    task_valid, task_corrected, task_info = \
        self.task_physics.validate_task_action(
            state_array, corrected_action, goal
        )
    if not task_valid:
        corrected_action = task_corrected  # Apply task correction
```

**Technical Concepts:**
- **Chain of Responsibility**: Validation happens in sequence (general → task-specific)
- **Cascading Corrections**: Each validation layer can further correct the action
- **Fail-Safe**: If task physics fails, general physics correction is used

---

## 8. Data Flow and State Management

### 8.1 State Extraction and Conversion

```python
# State comes in as dictionary from environment
state = {
    'observation': np.array([...]),  # Robot state, object state, etc.
    'desired_goal': np.array([...])  # Goal position
}

# Extract for physics processing
if isinstance(state, dict):
    obs = state.get('observation', np.array([]))
    goal = state.get('desired_goal', np.array([]))
    state_array = obs if len(obs) > 0 else goal
else:
    state_array = state  # Already array format

# Physics validation expects numpy array
is_valid, corrected_action, violation_info = \
    self.physics_guidance.validate_action(state_array, action)
```

**Technical Details:**
- **Type Checking**: Handles both dict and array state formats
- **Data Extraction**: Extracts relevant state components for physics
- **Format Conversion**: Converts between environment format and physics format

### 8.2 Action Space Transformations

```python
# Action space transformations:
# 1. RL Action Space: [-1, 1] (normalized)
# 2. Environment Action Space: Scaled by max_action
# 3. Physics Space: Unscaled meters

# RL → Environment (handled by environment)
action_env = action * max_action  # e.g., [-1, 1] → [-0.05, 0.05] m

# Environment → Physics (handled in validation)
action_physics = action[:3] * 0.01  # Convert to unscaled delta in meters

# Physics → RL (after correction)
corrected_action[:3] = corrected_delta_physics / 0.01  # Back to RL space
corrected_action[:3] = np.clip(corrected_action[:3], -1.0, 1.0)
```

**Technical Concepts:**
- **Coordinate System Mapping**: Converts between normalized RL space and physical space
- **Scaling Factors**: Handles environment-specific scaling (e.g., NeedlePick uses 5x scaling)
- **Bounding**: Ensures corrected actions stay within valid action space

---

## 9. Error Handling and Fail-Safe Mechanisms

### 9.1 Exception Handling

```python
def get_action(self, state, noise=False):
    action = super().get_action(state, noise)
    
    if self._should_use_whitebox() and self.physics_guidance is not None:
        try:
            # Physics validation
            is_valid, corrected_action, violation_info = \
                self.physics_guidance.validate_action(state_array, action)
            
            # Task-specific validation
            if self.task_physics is not None:
                try:
                    task_valid, task_corrected, task_info = \
                        self.task_physics.validate_task_action(...)
                    # ... apply corrections ...
                except Exception as e:
                    # If task physics fails, skip it (lenient)
                    pass  # Use general physics correction only
            
            # Apply corrections
            if not is_valid:
                action = corrected_action
        
        except Exception as e:
            # If physics validation fails completely, use original action
            # This prevents physics from breaking learning
            pass  # Fail-safe: return original action
    
    return action
```

**Technical Concepts:**
- **Defensive Programming**: Try-except blocks prevent crashes
- **Graceful Degradation**: Falls back to original action if validation fails
- **Non-Breaking Design**: Physics errors don't break the learning process

---

## 10. Statistics and Monitoring

### 10.1 Intervention Tracking

```python
# Statistics dictionary
self.whitebox_stats = {
    'n_physics_validated': 0,      # Total actions validated
    'n_physics_corrected': 0,      # Actions corrected by physics
    'n_task_validated': 0,         # Actions validated by task physics
    'n_task_corrected': 0          # Actions corrected by task physics
}

# Update during validation
if not is_valid:
    action = corrected_action
    self.whitebox_stats['n_physics_corrected'] += 1

self.whitebox_stats['n_physics_validated'] += 1
```

**Technical Details:**
- **Counter Pattern**: Tracks intervention frequency
- **Performance Monitoring**: Can compute intervention rate = corrected / validated
- **Debugging Support**: Helps identify when physics is too aggressive/lenient

---

## Summary: Key Technical Integration Points

1. **Inheritance with Composition**: Extends DEXBlackDROPS while composing physics modules
2. **Method Overriding**: Intercepts `get_action()` to add validation layer
3. **Template Method Pattern**: Extends parent methods while preserving core logic
4. **State Machine**: Phased training controls component activation
5. **Factory Pattern**: Dynamic loading of task-specific physics modules
6. **Chain of Responsibility**: Sequential validation (general → task-specific)
7. **Adaptive Scheduling**: Multi-factor weight annealing (time + performance)
8. **Coordinate Transformations**: Handles multiple coordinate systems
9. **Fail-Safe Design**: Exception handling ensures robustness
10. **Statistics Tracking**: Monitors intervention for analysis

This integration maintains the modularity and extensibility of the original DEX+BlackDROPS framework while adding physics guidance as a non-intrusive layer.

