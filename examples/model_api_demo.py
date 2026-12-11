# Build, simulate and plot a PT1 control loop with the block diagram scripting API.
# Run with: pykalkyl run examples/model_api_demo.py

#   r ──► (+) ─ e ─► [Kp] ─ u ─► [ 1 / (T s + 1) ] ──┬──► y
#          ▲ -                                       │
#          └─────────────────────────────────────────┘

Kp = 4.0   # proportional gain
T = 0.5    # plant time constant in seconds

close_models("all")
new_model("pt1_loop")
set_property("pt1_loop", "Solver", "ode4", "FixedStep", 0.005, "StopTime", 3)

insert_block("Step", "pt1_loop/r", time=0.2, after=1, Position=[40, 80, 80, 110])
insert_block("Sum", "pt1_loop/e", Inputs="+-", Position=[130, 80, 160, 110])
insert_block("Gain", "pt1_loop/Kp", gain=Kp, Position=[210, 80, 260, 110])
insert_block("TransferFunction", "pt1_loop/plant", numerator=[1], denominator=[T, 1],
          Position=[310, 75, 400, 115])
insert_block("Output", "pt1_loop/y", Position=[460, 80, 490, 110])
insert_block("VariableSink", "pt1_loop/log_y", name="y", Position=[460, 150, 530, 180])
insert_block("VariableSink", "pt1_loop/log_u", name="u", Position=[310, 150, 380, 180])

connect_blocks("pt1_loop", "r/1", "e/1")
connect_blocks("pt1_loop", "e/1", "Kp/1")
connect_blocks("pt1_loop", "Kp/1", "plant/1")
connect_blocks("pt1_loop", "plant/1", "y/1")
connect_blocks("pt1_loop", "plant/1", "e/2")
connect_blocks("pt1_loop", "plant/1", "log_y/1")
connect_blocks("pt1_loop", "Kp/1", "log_u/1")

out = simulate("pt1_loop")          # also writes y and u into the workspace
t = out.time
final = Kp / (1 + Kp)
print(f"Final value {y[-1]:.4f} (expected {final:.4f}), closed-loop time constant {T / (1 + Kp):.3f} s")

figure(1)
subplot(2, 1, 1)
plot(t, y)
yline(final, "--")
ylabel("y")
title("PT1 loop: step response")
subplot(2, 1, 2)
plot(t, u)
xlabel("Time (s)")
ylabel("u")

# save_model("pt1_loop", "pt1_loop.xml") stores the diagram for the graphical editor.
