# Architecture

```mermaid
flowchart LR
    Simulation --> Observation
    Observation --> Policy
    Keyboard --> HumanCommand
    HumanCommand --> Blending
    Policy --> Blending
    Blending --> Limits
    Limits --> IK
    IK --> Simulation
    Simulation --> Display
```

`main.py` runs this feedback loop at a target 50 Hz. Each physics control step
contains ten MuJoCo steps of 2 ms. Slow inference or rendering slows wall-clock
execution; the simulator never catches up by applying a burst of stale commands.

## State and frames

`config.Observation` contains joint angles, velocities and torques; peg-tip pose
and motion; the hole pose; and contact information. The tip is the Cartesian
control point. Positions use metres, rotations radians, forces newtons, and
quaternions use **w, x, y, z**. Base axes are fixed to the robot, not the camera.

The hole rotation matrix maps hole-frame vectors into the base frame. Its transpose
maps base-frame vectors into the hole frame. The hole's positive Z points outward.
`peg_to_hole_local` contains the two lateral offsets and **positive inward depth**,
so its third component has the opposite sign from ordinary hole-frame Z.
Do not treat this depth convention as a different rotation matrix.

A Cartesian command has six components: three linear and three angular velocities.
The arm has seven joints: joint-space control and six-dimensional Cartesian
control are different descriptions of motion. The seventh degree of freedom lets
the arm change posture while approximately preserving its tool motion.

## Physics and inverse kinematics

`simulation.Environment` builds the original peg, octagonal opening, bottom plate,
wall and table around the pinned Menagerie robot. It preserves inertias, actuators,
friction and contact parameters. Seeded resets vary the opening and starting pose.

The site Jacobian relates seven joint velocities to the six-component tool twist.
Damped least-squares inverse kinematics avoids amplifying near-singular directions;
a null-space posture term pulls toward the original home posture. Joint position
and velocity limits, Cartesian speed and acceleration limits, workspace bounds,
and bounded servo target errors constrain the command before physics advances.
Contact force, jamming, bounds and bottom contact determine task status. A hold
clears queued and filtered commands and anchors the joint target to the current
pose; the UI pauses physics during hold. This is a simulation control, not a
physical emergency-stop guarantee.

## Learned inference

Imitation learning fits commands from demonstrations. Training is outside this
classroom project. `policy.py` retains the checkpoint-compatible ACT and MLP
inference networks; the training posterior and losses are removed.

`observations.encode_state` forms 15 features: hole-relative position, peg axis,
linear/angular motion in the hole frame, two contact flags and force. Four states
spaced two control steps apart form the input history. Checkpoint normalization
is applied exactly as in the original implementation.

Action Chunking with Transformers (ACT) predicts a sequence of future twists using
learned query tokens and a transformer decoder, conditioned on state and the zero
latent used at inference. The MLP predicts a chunk directly. Chunk length and
network sizes come from the checkpoints. Outputs are denormalized, transformed
back into the base frame, and stripped of rotation around the peg's own axis.

Temporal aggregation averages overlapping predictions for the current step, giving
more weight to recent chunks. The ensemble averages independently trained members.
Its uncertainty is normalized disagreement, not a probability of failure.
Actual checkpoint loading and performance remain unverified until files are available.

## Human input and shared control

`controller.get_action` maps held keys to base-frame twists. The scalar baseline in
`SharedControl.combine_actions` blends human and policy commands with a weight
that ramps up to 0.3, and temporarily yields when human motion opposes the policy.
The simulator applies constraints after arbitration. Space and focus loss override
both sources. Input mapping and arbitration are deliberately easy to replace.

`interface.Interface` handles GLFW events and MuJoCo rendering on the same thread.
Its overlay displays measured state, each command source, the combined command and
ensemble disagreement. Reset clears policy history and assistance state.

References: [MuJoCo Python API](https://mujoco.readthedocs.io/en/stable/python.html),
[PyTorch CPU installation](https://pytorch.org/get-started/locally/).
