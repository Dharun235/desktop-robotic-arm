# Arm selection: compact, strong, cheapest

Constraints: small desk footprint, pick/place of small objects (game pieces, pens,
small boxes), all structure printed for free on university printers, buy only
motors + electronics. Prices checked 2026-11-29 (USD, before shipping/VAT; EU
prices are usually ~20–30% higher after VAT).

## 1. What sets strength in a small arm

Holding torque at the shoulder ≈ (payload × reach) + (moving mass × its lever arm).
Shrinking reach is the cheapest way to get strength: halving reach halves torque.

Example with Feetech STS3215 12V (30 kg·cm stall ≈ 2.9 N·m; usable continuous
≈ 1/3 of stall ≈ 1.0 N·m before overheating):

| Layout | Payload 200 g at reach | Arm self-load | Shoulder torque | Margin vs 1.0 N·m |
| --- | --- | --- | --- | --- |
| Serial arm, 280 mm reach, 3 servos + gripper carried on arm (~350 g at ~120 mm) | 0.55 N·m | 0.41 N·m | ~0.96 N·m | none |
| Serial arm, 220 mm reach | 0.43 N·m | 0.32 N·m | ~0.75 N·m | ~25% |
| Palletizer, 220 mm reach, motors in base (~150 g moving at ~110 mm) | 0.43 N·m | 0.16 N·m | ~0.59 N·m | ~40% |

Takeaway: a short working radius (~200–230 mm) and keeping motors out of the moving
links matter more than motor choice.

### MuJoCo check (SO-101, stock vs shortened links)

`desktop_arm.torque_reach` loads the upstream SO-101 MJCF (inertials only), scales upper arm
and forearm, adds a payload at the gripper frame, and finds the lowest-torque
top-down grasp (gripper vertical, 10–40 mm above table) at each radius. Static
gravity torque, link masses kept constant when shortened.

```sh
make fetch-resources   # needs resources/so101/so101_new_calib.xml
python -m desktop_arm.torque_reach --payload 0.2
```

Payload 200 g, shoulder_lift / elbow_flex torque in N·m, max payload at 1.0 N·m:

| Link scale | Top-down reach | r = 0.15 m | r = 0.20 m | r = 0.25 m | r = 0.30 m |
| --- | --- | --- | --- | --- | --- |
| 1.0 (stock) | 0.30 m | 0.37 / 0.51, 681 g | 0.59 / 0.55, 541 g | 0.86 / 0.56, 283 g | 1.14 / 0.57, 137 g |
| 0.9 | 0.27 m | 0.37 / 0.46, 779 g | 0.60 / 0.50, 533 g | 0.87 / 0.51, 275 g | unreachable |
| 0.8 | 0.25 m | 0.38 / 0.42, 908 g | 0.61 / 0.45, 525 g | 0.89 / 0.45, 265 g | unreachable |
| 0.7 | 0.22 m | 0.35 / 0.37, 1074 g | 0.62 / 0.39, 511 g | unreachable | unreachable |

Result: **at a given radius, shoulder torque is the same for every link length.**
It is set by how far the load sits from the base, not by link length. Shortening
only trims elbow torque slightly and removes the far, weak part of the workspace.
So keep the stock SO-101 and place the work area close: within ~0.22 m the stock
arm carries 400 g+ under the 1.0 N·m continuous assumption; beyond 0.27 m it drops
under 200 g. Dynamic moves add load on top of these static numbers.

Current `sim/scene.xml` board (custom arm) puts cells at 0.175–0.327 m radius; for the
SO-101 the 3×3 board must move to roughly 0.10–0.25 m.

## 2. Candidate arms (open, printable, working)

| Arm | DOF | Motors | Footprint / reach | Payload | Motor+board cost | Sim model | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **SO-101** (TheRobotStudio / LeRobot) | 5 + gripper | 6× STS3215 | small base, ~280 mm-class reach | ~200–300 g | ~$110–130 | MJCF already in `resources/so101/` | Best supported; reach is at its torque limit |
| **Palletizer style** (EEZYbotARM MK2/MK3 geometry, Dobot-like) | 3 + wrist yaw + gripper | remix to 5× STS3215 (original uses MG996R hobby servos) | ~200×200 mm base area | ~300 g+ at short reach | ~$95–110 | must build (closed chain → MuJoCo equality constraints) | Strongest per servo, gripper stays level automatically; custom work |
| **Compact SCARA** (HowToMechatronics style) | 4 | 4× NEMA17 + TMC2209, belts, lead screw | very small base, planar workspace | 0.5 kg+ | ~$120–180 plus bearings/rods | must build | Most precise; more parts, homing switches, tall Z column |
| Koch v1.1 | 5 + gripper | Dynamixel XL430/XL330 | similar to SO-101 | low | ~$300+ | community | Dynamixel too expensive for this budget |
| PAROL6 | 6 | NEMA17 + gearboxes | 400 mm reach | 0.5–1 kg | €2,000+ kit (board alone ~€260) | yes | Overkill and expensive |
| Arctos / Thor / AR4 / Moveo | 6 | NEMA17/23 | 600 mm+ reach | 0.75–2 kg | €350–2,000 | partial | Too big for desk, too costly |
| Hobby-servo arms (MG996R) | 4–6 | PWM servos | small | low | ~$30–60 | n/a | No position feedback, jitter, wear; rejected |

## 3. Motors

| Option | Unit price | Feedback | Wiring | Notes |
| --- | --- | --- | --- | --- |
| **Feetech STS3215 12V 30 kg (C018/C047)** | ~$14–16 AliExpress/Alibaba, $25 Seeed, $28 Amazon US, $32 RobotShop | 12-bit magnetic encoder, position/load/temp/voltage readback | daisy-chain TTL bus | Best value; LeRobot + SO-101 standard |
| STS3215 7.4V | ~$12–14 | same | same | Weaker; only for a leader/teleop arm |
| Hiwonder LX-16A / HTS-35H | ~$15–20 | potentiometer, coarser | own bus protocol | No advantage, different SDK |
| Dynamixel XL430-W250 | ~$50 | excellent | TTL bus | 1.5 N·m stall, 3× the price of STS3215 for less torque |
| NEMA17 + TMC2209 | ~$10 + ~$4 | none (open loop, needs homing switches) | step/dir per motor | Strong with belts/gearbox; more printed + mechanical parts |
| NEMA17 + MKS SERVO42C/D closed loop | ~$20–48 | encoder | step/dir or RS485 | Fixes lost steps; price climbs fast |

Decision: **STS3215 12V 30 kg** on every joint. One SDK, one cable chain, encoder
feedback for sim-to-real, ~$15 each when bought from the Feetech AliExpress store.

## 4. Control board

| Option | Price | Notes |
| --- | --- | --- |
| **Waveshare Bus Servo Adapter (A)** or Feetech FE-URT-1 | ~$8–12 | USB-serial to servo bus; Pi 5 or Mac runs the control loop. Matches LeRobot. |
| Waveshare ESP32 Servo Driver / General Driver for Robots | ~$15–35 | Onboard ESP32 + Wi-Fi; useful only if the arm must run without the Pi |
| BTT SKR Pico / SKR 1.4 + TMC2209 | ~$25–45 | Only for the stepper/SCARA route |

Decision: **USB bus adapter (~$10)** driven from the Pi 5 (`/dev/ttyACM*`). No
microcontroller firmware to maintain.

## 5. Recommendation

1. **Build SO-101 follower now, stock link lengths** (MuJoCo check above shows
   shortening does not add strength). Keep the work area within ~0.22 m. It is already in the
   MuJoCo baseline, LeRobot drives it, and parts are proven. Print at the
   university in PLA+ (or PETG for the shoulder/elbow brackets), 4 walls, 30–40%
   gyroid infill for load-bearing links.
2. **If the 20-pick test in `HARDWARE.md` shows the shoulder overheating or
   sagging**, move to a palletizer remix using the same STS3215 servos and board.
   Validate it in MuJoCo first (parallelogram links as equality constraints).
3. Skip SCARA and steppers unless sub-millimeter repeatability becomes a
   measured need.

## 6. Shopping list (SO-101 follower, motors + electronics only)

| Item | Qty | Approx. price |
| --- | --- | --- |
| Feetech STS3215 12V 30 kg (C018 or C047) | 6 (+1 spare) | $90–112 |
| Bus servo USB adapter (Waveshare (A) or FE-URT-1) | 1 | $10 |
| 12V 5A DC power supply, 5.5×2.1 mm | 1 | $10–12 |
| M2/M3 screw assortment, 3-pin servo cables (if not included) | 1 | $8 |
| ParaFlex gripper prints (PLA/PETG body, TPU fins), 100 mm arm riser | — | free (uni) |
| M3x30 screws + nuts for ParaFlex | 4 | in assortment |
| **Total** | | **~$120–145** |

Already owned: Pi 5 (4 GB), Mac M2, USB camera (add ~$15 if not).

Gripper: [ParaFlex](https://github.com/FrederikHasecke/paraflex-gripper) instead of the stock
jaw. It is driven by the same 6th STS3215, so the cost is unchanged; it adds a wrist camera
mount. `desktop_arm.chess_sim` verifies it on a 25 mm-square board (see SIMULATION.md).

## Sources

- SO-101 parts cost and arm comparison: https://anninrobotics.com/open-source-robot-arm
- SO-ARM100/101 repo and BOM: https://github.com/TheRobotStudio/SO-ARM100
- STS3215 prices: Alibaba listing ($13–16), Seeed ($24.99), RobotShop ($31.71), Amazon US ($27.99)
- Palletizer printed arm reference: https://hackaday.io/project/182652-3d-printed-palletizing-robot-arm
- EEZYbotARM MK2: https://www.instructables.com/EEZYbotARM-Mk2-3D-Printed-Robot/
- SCARA reference: https://howtomechatronics.com/projects/scara-robot-how-to-build-your-own-arduino-based-robot/
- Dynamixel torque table: https://www.generationrobots.com/blog/en/how-to-choose-the-right-dynamixel-servomotor/
- PAROL6 pricing discussion: https://news.ycombinator.com/item?id=43060818
