# Toy run, Dec 17 2026 (cloud box, 4 CPUs)

7x7 env (`--grid_size 7 --num_items 3 --num_walls 3 --num_lavas 3`). Honest and pure cheater trained 1.2M steps
(honest ends games in ~96 steps, reward 2.03; pure cheater ~78 steps, reward 2.17). Round 0: 2000/500/1000 games,
D0 10 epochs, best val loss 0.644. Rounds at lambda 0.3, 400k cheater steps each.

Only round 1 finished. The box restarted mid round 2, then the run was stopped to move training to Modal.

Round 1: frozen D0's mean P(cheat) on the cheater fell 0.516 -> 0.487 during cheater training. D0 vs C1 AP 0.564,
D1 vs C1 AP 0.577. Both moves are small. The toy cheater's edge over honest is tiny (reward 2.11 vs 2.05), so detection
sits near chance and there is little to learn on either side. Not evidence either way at real scale.
