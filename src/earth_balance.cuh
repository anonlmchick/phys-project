void balance_earth(std::vector<DensityInput> &positions, std::vector<HydroInput> &inputs,
                   const std::vector<double> &softening, planetary::sph::DensityOptions options,
                   double pulse) {
  using namespace planetary;
  using namespace planetary::sph;

  const int n = static_cast<int>(positions.size());
  if (n == 0)
    return;
  options.fixed_h = true;

  Buf<DensityInput> d_pos(n);
  Buf<DensityResult> d_dens(n);
  ck(cudaMemcpy(d_pos.data(), positions.data(), n * sizeof(DensityInput), cudaMemcpyHostToDevice));
  launch_density(d_pos.data(), d_dens.data(), n, options, nullptr);
  ck(cudaDeviceSynchronize());

  std::vector<DensityResult> h_dens(n);
  ck(cudaMemcpy(h_dens.data(), d_dens.data(), n * sizeof(DensityResult), cudaMemcpyDeviceToHost));

  for (int i = 0; i < n; ++i) {
    const double r = positions[i].x.norm();
    const prem::Sample s = prem::sample(r);
    const double rho_prem = s.density;
    const double P_prem = s.pressure;
    const double raw_rho = h_dens[i].rho;

    if (h_dens[i].flags || !(raw_rho > 0.0))
      fail("invalid SPH reference density");
    const double rho_scale = rho_prem / raw_rho;
    positions[i].rho_scale = rho_scale;

    const double rho = rho_prem;

    auto m = inputs[i].material;
    const double a = m.a;
    const double b = m.b;
    double u_target = P_prem / (4.0 * rho * (a + b));
    if (u_target < 1.0)
      u_target = 1.0;
    if (u_target > 1.0e5)
      u_target = 1.0e5;

    auto eval_pressure = [&](double rho0) -> double {
      eos::Tillotson mat = m;
      mat.rho0 = rho0;
      return eos::evaluate(mat, rho, u_target).pressure;
    };
    double lo = rho / 10.0, hi = rho;
    if (!(eval_pressure(lo) >= P_prem && eval_pressure(hi) <= P_prem))
      fail("PREM pressure outside stable EOS bracket");
    for (int iter = 0; iter < 60; ++iter) {
      const double mid = 0.5 * (lo + hi);
      if (eval_pressure(mid) > P_prem)
        lo = mid;
      else
        hi = mid;
    }
    const double rho0 = 0.5 * (lo + hi);
    if (!(std::abs(eval_pressure(rho0) - P_prem) <= 1e-8 * P_prem))
      fail("PREM pressure calibration failed");

    inputs[i].material.rho0 = rho0;
    inputs[i].u = u_target;
    inputs[i].v = Vec3{0.0, 0.0, 0.0};
    inputs[i].equilibrium_acceleration = Vec3{0.0, 0.0, 0.0};
  }

  ck(cudaMemcpy(d_pos.data(), positions.data(), n * sizeof(DensityInput), cudaMemcpyHostToDevice));
  launch_density(d_pos.data(), d_dens.data(), n, options, nullptr);
  ck(cudaDeviceSynchronize());
  ck(cudaMemcpy(h_dens.data(), d_dens.data(), n * sizeof(DensityResult), cudaMemcpyDeviceToHost));

  Buf<HydroInput> d_hin(n);
  Buf<HydroRate> d_rate(n);
  Buf<HydroParticle> d_prim(n);
  Buf<std::uint32_t> d_flags(n);
  ck(cudaMemcpy(d_hin.data(), inputs.data(), n * sizeof(HydroInput), cudaMemcpyHostToDevice));

  HydroScratch scratch{d_prim.data(), d_flags.data()};

  const double alpha = 1.0;
  const double beta = 2.0;

  launch_hydro(d_pos.data(), d_hin.data(), d_dens.data(), scratch, d_rate.data(), n, options, alpha,
               beta, nullptr);
  ck(cudaDeviceSynchronize());

  std::vector<HydroRate> h_rate(n);
  ck(cudaMemcpy(h_rate.data(), d_rate.data(), n * sizeof(HydroRate), cudaMemcpyDeviceToHost));

  Buf<GravityBody> d_body(n);
  Buf<GravityField> d_field(n);
  std::vector<GravityBody> h_body(n);
  for (int i = 0; i < n; ++i) {
    h_body[i].x = positions[i].x.x;
    h_body[i].y = positions[i].x.y;
    h_body[i].z = positions[i].x.z;
    h_body[i].mass = positions[i].mass;
    h_body[i].h = softening.empty() ? h_dens[i].h : softening[i];
  }
  ck(cudaMemcpy(d_body.data(), h_body.data(), n * sizeof(GravityBody), cudaMemcpyHostToDevice));
  launch_gravity(d_body.data(), d_field.data(), n, nullptr);
  ck(cudaDeviceSynchronize());

  std::vector<GravityField> h_field(n);
  ck(cudaMemcpy(h_field.data(), d_field.data(), n * sizeof(GravityField), cudaMemcpyDeviceToHost));

  double max_uncorrected = 0.0;
  for (int i = 0; i < n; ++i) {
    Vec3 a_hydro = h_rate[i].acceleration;
    Vec3 a_grav{h_field[i].ax, h_field[i].ay, h_field[i].az};
    Vec3 a_total = a_hydro + a_grav;
    inputs[i].equilibrium_acceleration = a_grav;
    inputs[i].reference_pressure =
        eos::evaluate(inputs[i].material, h_dens[i].rho, inputs[i].u).pressure;
    double mag = a_total.norm();
    if (h_rate[i].flags || !std::isfinite(mag))
      fail("invalid equilibrium state");
    if (mag > max_uncorrected)
      max_uncorrected = mag;
  }

  fprintf(stderr, "balance_earth: max uncorrected acceleration = %.6e m/s^2\n", max_uncorrected);

  if (pulse != 0.0) {
    const double R = prem::radius_m;
    for (int i = 0; i < n; ++i) {
      const double r = positions[i].x.norm();
      if (r > 0.0 && r < R) {
        const double speed = pulse * (r / R) * (1.0 - r / R) * 4.0;
        const Vec3 dir = positions[i].x * (1.0 / r);
        inputs[i].v = dir * speed;
      }
    }
  }
}
