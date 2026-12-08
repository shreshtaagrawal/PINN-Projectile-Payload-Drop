# Hitting the Target from a Drone: Inverse Physics-Informed Neural Networks for UAV Payload Release

A delivery drone releases a box that has to land inside a target zone. Once the box leaves the drone, nothing can steer it.
This project answers one question:

> **Given a target, what release speed, climb angle and heading should the drone use?**

The only inputs are what a drone can measure: height (barometer), position (GNSS), wind (autopilot EKF estimate), payload
mass and size. We build up the answer in seven notebooks, going from a single vacuum trajectory to 4,000 Monte Carlo drops
with drag, crosswind, gusts, rotor downwash, mount vibration, tumbling and sensor noise. The tools are physics-informed
neural networks (PINNs), with RK4 as the reference solution.

**Authors:** Shreshta Agrawal, Department of Aerospace Engineering, IIT Kharagpur
**Supervisor:** Prof. Priyam Chakraborty (research internship, 2026). The work was also presented as a course term paper.

---

## Key results

| What | Result |
|---|---|
| Drag-aware forward PINN vs RK4 (300 unseen releases) | mean landing error **3.1 cm** |
| Inverse PINN with drag (one target) | 7.68 m/s vs 7.69 m/s numerical optimum, RK4 miss **4.1 cm** |
| Inverse network + Newton, with drag (300 targets) | median miss **3.9 cm** (vacuum aim in real air: 1.83 m) |
| Inverse network + Newton, with crosswind (300 missions, wind up to 8 m/s) | median miss **1.9 cm** (wind ignored: 1.76 m) |
| Monte Carlo, 4,000 drops with every disturbance | **99.7 %** inside the 2.5 m zone, CEP50 0.84 m (naive aim: 5 %, CEP50 3.82 m) |
| Biggest error sources (error budget) | GNSS position (0.60 m), Dryden gusts (0.41 m); rotor downwash only 0.01 m |

---

## Method in brief

**1. The network is the trajectory.** A PINN takes scaled time τ = t/T and outputs a correction **N**(τ). We use a hard
constraint so the initial conditions are always satisfied exactly:

$$\hat{\mathbf r}(\tau)=\mathbf r_0+\mathbf v_0\,T\,\tau+L\,\tau^2\,\mathbf N(\tau)$$

At τ = 0 this gives the release point, and the τ² term has zero slope there, so the release velocity is also exact.
The network only has to learn how gravity and drag bend the path.

**2. Physics loss, no data.** Automatic differentiation gives the network's acceleration. The loss is the residual of
Newton's second law with quadratic drag relative to the air:

$$\ddot{\mathbf r}=-g\hat{\mathbf y}-k\lVert\mathbf v-\mathbf w\rVert(\mathbf v-\mathbf w),\qquad k=\frac{\rho C_D A}{2m}$$

At drone speeds the box has Re ≈ 10⁵, so drag is quadratic (C_D ≈ 1.05). For our 1 kg, 15 cm box, k = 0.0145 m⁻¹.
Training uses Adam first, then L-BFGS.

**3. Inverse PINN.** The release speed, angle and flight time become trainable parameters, like network weights:

$$\mathcal L=\mathcal L_{\text{physics}}+10\,\mathcal L_{\text{landing}}+\lambda\,(u_0/u_{max})^2,\qquad \lambda=10^{-3}$$

Many releases hit the same target (a fast flat throw or a slow lob), so the small λ term picks the slowest, gentlest one.

**4. Instant inverse network + Newton.** Solving one inverse PINN takes about 11 minutes on a CPU. So we also train one
network that maps (height, distance, wind, k) straight to a release command, using the drag PINN as a differentiable
physics model and no solved examples. A few Newton steps, with the Jacobian from autograd, then remove the remaining miss.

**5. Crosswind.** In a frame moving with a steady wind there is no wind, so the box starts with velocity **v**₀ − **w**.
We solve the calm problem in the air frame and add the drift **w**T.

**6. Ground truth.** Every answer is flown in an RK4 integrator. On a linear-drag test case with an exact solution, RK4 is
accurate to 10⁻¹² m at Δt = 5 ms (Euler: 2.5 cm).

---

## Notebooks

Run them **in order**. Notebook 3 trains the drag PINN (`models/surrogate.pt`), which Notebooks 4–7 load, and
Notebook 7 loads the crosswind network from Notebook 6.

| # | Notebook | What it does | Main result |
|---|---|---|---|
| 1 | `01_P1A_Single_Launch_and_Sensitivity.ipynb` | One PINN for one vacuum launch; how wrong it is when the release changes | 0.14 cm path error; a 5 % faster release moves the landing 0.56 m |
| 2 | `02_P1A_General_Network_and_Limits.ipynb` | One PINN for every launch, (τ, u₀, θ₀, h) → (x, y); limits of range and of the vacuum model | 0.54 cm mean error in range; ignoring air costs up to 1.8 m |
| 3 | `03_P1B_Air_Resistance_RK4_PINN.ipynb` | Reynolds number and drag law, Euler vs RK4 convergence, drag-aware PINN | 3.1 cm mean error vs RK4 |
| 4 | `04_P2A_Inverse_PINN_No_Air.ipynb` | Inverse PINN and instant inverse network in vacuum, checked against the exact minimum-speed release | 6.99 vs 7.00 m/s; speed 0.04 % above the minimum |
| 5 | `05_P2B_Inverse_PINN_With_Air.ipynb` | Inverse problem with drag, checked against an RK4-based numerical optimum | median miss 3.9 cm vs 1.83 m for the vacuum aim |
| 6 | `06_P3_Crosswind_Inverse_3D.ipynb` | 3-D inverse problem with crosswind: speed, angle and heading | median miss 1.9 cm vs 1.76 m with wind ignored |
| 7 | `07_P4_Turbulence_Vibration_Finite_Size.ipynb` | Rotor downwash (momentum theory), mount vibration, tumbling, Dryden gusts, sensor errors; 4,000-drop Monte Carlo, error budget, robust aiming | 99.7 % in the zone; release lower for a tighter cloud |

---

## Figures

| | |
|---|---|
| ![Drag PINN vs RK4](figures/nb3_air_resistance.png) | ![Crosswind inverse](figures/nb6_crosswind_inverse.png) |
| ![Monte Carlo landing clouds](figures/nb7_disturbances.png) | ![Robust aiming](figures/nb7_robust_aiming.png) |

---

## How to run

```bash
pip install numpy scipy torch matplotlib jupyter
jupyter notebook
```

- Runs on a CPU; no GPU needed. Seeds are fixed, so you should get the numbers above.
- **Training is slow on a laptop.** Notebooks 2, 3, 5 and 6 each took 7–8 hours on our machine. The trained weights are
  saved in `models/`, so you can skip retraining by loading them.
- Each notebook writes its plots to `figures/`, its trained networks to `models/` and its key numbers to `results/nbX.json`.

```
├── 01_P1A_Single_Launch_and_Sensitivity.ipynb
├── 02_P1A_General_Network_and_Limits.ipynb
├── 03_P1B_Air_Resistance_RK4_PINN.ipynb
├── 04_P2A_Inverse_PINN_No_Air.ipynb
├── 05_P2B_Inverse_PINN_With_Air.ipynb
├── 06_P3_Crosswind_Inverse_3D.ipynb
├── 07_P4_Turbulence_Vibration_Finite_Size.ipynb
├── figures/        plots from every notebook
├── models/         trained networks (.pt)
├── results/        key numbers (.json)
└── presentation.pptx
```

---

## Limitations and next steps

- Simulated data only. Next: real drop tests from a drone to validate the model.
- Point-mass box with constant C_D. Tumbling is treated as a ±15 % uncertainty in k, not modelled as rigid-body rotation.
- Uniform, steady wind in the inverse networks. Next: wind that varies with height.
- The inverse network is trained on a perfect world. It could instead be trained on the average miss over random
  disturbances, or extended to Bayesian PINNs that predict a landing distribution.

---

## References

- Raissi, Perdikaris & Karniadakis (2019). Physics-informed neural networks. *J. Comput. Phys.* 378.
- Lagaris, Likas & Fotiadis (1998). Artificial neural networks for solving ODEs and PDEs. *IEEE Trans. Neural Netw.*
- Rathore et al. (2024). Challenges in training PINNs: a loss landscape perspective. *ICML*.
- Sivaprasad et al. (2025). PINN for launch conditions from a target location. *Ballistics 2025*.
- Mathisen et al. (2017). Precision aerial drop from a small UAV. *IFAC-PapersOnLine*.
- Leishman (2006). *Principles of Helicopter Aerodynamics*. Hoerner (1965). *Fluid-Dynamic Drag*.
- MIL-F-8785C, Dryden turbulence model. Rao (2017). *Mechanical Vibrations*.
