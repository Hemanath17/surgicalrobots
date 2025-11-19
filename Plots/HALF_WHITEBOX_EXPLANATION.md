# Half WhiteBox Algorithm - Presentation Slides

## Slide 1: What is Half WhiteBox?

### Title: Half WhiteBox: Hybrid Physics-Guided Reinforcement Learning

### Key Points (5 points):

1. **Hybrid Approach**: Combines known physics constraints (white box) with learned policy (black box) to guide action selection and improve sample efficiency

2. **Physics Knowledge Integration**: Uses domain knowledge including:
   - Robot workspace boundaries and kinematics constraints
   - Task-specific physics (grasp angles, force limits, approach speeds)
   - Safety constraints (collision avoidance, action magnitude limits)

3. **Action Validation & Correction**: Validates each action from the learned policy against physics constraints and corrects violations before execution

4. **Adaptive Weighting**: Dynamically adjusts physics intervention strength based on training progress - strong guidance early, minimal interference when policy is well-learned

5. **Non-Intrusive Design**: Only intervenes when actions violate critical constraints, allowing the RL agent to learn freely while ensuring safety and feasibility

---

## Slide 2: Working of Half WhiteBox

### Title: How Half WhiteBox Works

### Architecture Flow:

```
Learned Policy (DEX+BlackDROPS)
         ↓
    Action Generated
         ↓
    ┌─────────────────┐
    │ Physics Guidance│
    │   Module        │
    └─────────────────┘
         ↓
    ┌─────────────────┐     ┌──────────────────┐
    │ 1. Workspace    │     │ 2. Task-Specific │
    │    Validation   │ →   │    Physics       │
    │    - Boundaries │     │    - Grasp angles│
    │    - Magnitude  │     │    - Force limits│
    └─────────────────┘     └──────────────────┘
         ↓
    Action Valid?
         ├─ YES → Execute Action
         └─ NO  → Correct Action → Execute
```

### Key Components:

1. **Physics Guidance Module** (`PhysicsGuidance`):
   - Validates actions against workspace boundaries
   - Checks action magnitude limits
   - Projects invalid actions back to feasible space

2. **Task-Specific Physics** (`NeedlePickPhysics`, `PegTransferPhysics`, etc.):
   - Validates task-specific constraints (grasp angles, approach speeds)
   - Provides domain knowledge for each surgical task
   - Corrects actions that violate task-specific rules

3. **Adaptive Weight Schedule**:
   - **Early Training**: High physics weight (0.03-0.04) for strong guidance
   - **Mid Training**: Annealed weight (gradually reduced)
   - **Late Training**: Minimal weight (0.01 or 0.0) to let policy dominate

4. **Phased Training Strategy**:
   - **Phase 1 (0-750 episodes)**: WhiteBox DISABLED - pure learning
   - **Phase 2 (750-1500 episodes)**: WhiteBox ENABLED - physics guidance
   - **Phase 3 (1500+ episodes)**: WhiteBox minimal - fine-tuning

5. **Validation Process**:
   - Extract robot position from state
   - Check if next position violates workspace bounds
   - Check if action magnitude exceeds limits
   - Project/correct action if violations detected
   - Apply task-specific corrections (grasp angles, forces)

---

## Slide 3: Integration of Half WhiteBox into DEX+BlackDROPS

### Title: Integration Architecture: DEX + BlackDROPS + Half WhiteBox

### Integration Flow:

```
DEX-BlackDROPS-WhiteBox Agent
    │
    ├─ Inherits from DEXBlackDROPS
    │   ├─ DEX: Demonstration-guided exploration
    │   └─ BlackDROPS: Uncertainty-based exploration
    │
    └─ Adds WhiteBox Layer
        ├─ PhysicsGuidance Module
        │   ├─ KinematicsWrapper (workspace limits)
        │   └─ Constraint validation
        │
        └─ Task-Specific Physics
            ├─ NeedlePickPhysics
            ├─ PegTransferPhysics
            └─ TissueManipulationPhysics
```

### Integration Points (5 key integration mechanisms):

1. **Action Selection Override** (`get_action()` method):
   - DEX+BlackDROPS generates action from learned policy
   - WhiteBox intercepts action before execution
   - Validates and corrects action using physics constraints
   - Returns corrected action to environment

2. **Phased Training Integration**:
   - WhiteBox can be enabled/disabled based on training phase
   - Phase 1: Disabled to allow pure exploration
   - Phase 2+: Enabled for physics-guided refinement
   - Controlled via `_should_use_whitebox()` method

3. **Adaptive Weight Integration**:
   - Physics weight adapts based on evaluation success rate
   - High performance (SR > 90%): Minimal intervention
   - Low performance (SR < 50%): Strong guidance
   - Integrated via `_current_physics_weight()` method

4. **Task-Specific Module Loading**:
   - Automatically detects task type from configuration
   - Loads appropriate physics module (NeedlePick, PegTransfer, etc.)
   - Each task has specialized constraints and validation rules

5. **Non-Breaking Integration**:
   - Fail-safe design: If physics validation fails, original action is used
   - Statistics tracking for monitoring intervention frequency
   - Minimal performance overhead (only validates, doesn't retrain)

### Code Integration Example:

```python
class DEXBlackDROPSWhiteBox(DEXBlackDROPS):
    def __init__(self, env_params, sampler, agent_cfg):
        super().__init__(env_params, sampler, agent_cfg)  # Inherit DEX+BlackDROPS
        # Initialize WhiteBox
        self.physics_guidance = PhysicsGuidance(...)
        self.task_physics = NeedlePickPhysics(...)
    
    def get_action(self, state, noise=False):
        action = super().get_action(state, noise)  # Get DEX+BlackDROPS action
        # Apply WhiteBox validation
        if self._should_use_whitebox():
            is_valid, corrected_action, _ = self.physics_guidance.validate_action(
                state, action
            )
            if not is_valid:
                action = corrected_action  # Use corrected action
        return action
```

### Benefits of Integration:

- **Sample Efficiency**: Physics guidance reduces exploration of invalid actions
- **Safety**: Ensures actions respect workspace and safety constraints
- **Performance**: Improves success rates by 6-16% across tasks
- **Flexibility**: Can be enabled/disabled based on training phase
- **Modularity**: Easy to add new task-specific physics modules

---

## Summary: Key Integration Mechanisms

1. **Inheritance-Based Architecture**: WhiteBox extends DEXBlackDROPS, inheriting all DEX and BlackDROPS capabilities

2. **Action Interception**: Overrides `get_action()` to validate and correct actions before execution

3. **Phased Activation**: Can be enabled/disabled based on training phase for optimal learning

4. **Adaptive Weighting**: Physics intervention strength adapts to policy performance

5. **Task-Specific Modules**: Loads specialized physics validators for each surgical task

6. **Fail-Safe Design**: If physics validation fails, original action is used to prevent breaking learning

7. **Statistics Tracking**: Monitors intervention frequency for analysis and debugging

