#pragma once
#include <cstdint>
#include <cmath>

#ifdef __CUDACC__
#define EOS_HOSTDEV __host__ __device__
#else
#define EOS_HOSTDEV
#endif

namespace planetary {
namespace eos {

struct Tillotson {
  double rho0, a, b, alpha, beta;
  double u0, u_iv, u_cv;
  double A, B, p_min;
  double vacuum_sound_speed = 0.0;
};

struct State {
  double pressure;
  double sound_speed_sq;
  std::uint32_t flags;
};

struct SimonGlatzel {
  double t0, a, c, cv;
};

EOS_HOSTDEV inline double melt_energy(SimonGlatzel model, double pressure) {
  if (!(model.t0 > 0.0 && model.a > 0.0 && model.c > 0.0 && model.cv > 0.0) ||
      !std::isfinite(model.t0) || !std::isfinite(model.a) || !std::isfinite(model.c) ||
      !std::isfinite(model.cv) || !std::isfinite(pressure)) {
    return std::nan("");
  }
  double p_pos = (pressure > 0.0) ? pressure : 0.0;
  double base = 1.0 + p_pos / model.a;
  double exponent = 1.0 / model.c;
  double temp = model.t0 * std::pow(base, exponent);
  double energy = model.cv * temp;
  if (!std::isfinite(energy))
    return std::nan("");
  return energy;
}

EOS_HOSTDEV inline double shear_fraction(double u, double u_m) {
  if (!std::isfinite(u) || !std::isfinite(u_m) || u < 0.0 || u_m <= 0.0) {
    return std::nan("");
  }
  if (u <= 0.5 * u_m)
    return 1.0;
  if (u >= u_m)
    return 0.0;
  return (u_m - u) / (0.5 * u_m);
}

struct RawDerivatives {
  double P, dPdrho, dPdu;
};

EOS_HOSTDEV inline bool valid_params(const Tillotson &m) {
  return std::isfinite(m.rho0) && std::isfinite(m.a) && std::isfinite(m.b) &&
         std::isfinite(m.alpha) && std::isfinite(m.beta) && std::isfinite(m.u0) &&
         std::isfinite(m.u_iv) && std::isfinite(m.u_cv) && std::isfinite(m.A) &&
         std::isfinite(m.B) && std::isfinite(m.p_min) && std::isfinite(m.vacuum_sound_speed) &&
         m.vacuum_sound_speed >= 0.0 && m.vacuum_sound_speed <= 1e150 && m.rho0 > 0.0 &&
         m.u0 > 0.0 && m.u_cv > m.u_iv && m.u_iv >= 0.0 && m.alpha >= 0.0 && m.beta >= 0.0 &&
         m.A >= 0.0 && m.B >= 0.0 && m.p_min <= 0.0;
}

EOS_HOSTDEV inline RawDerivatives evaluate_raw(const Tillotson &m, double rho, double u) {
  RawDerivatives rd{0.0, 0.0, 0.0};
  if (!(rho > 0.0) || !(u >= 0.0) || !std::isfinite(rho) || !std::isfinite(u)) {
    rd.P = std::nan("");
    rd.dPdrho = std::nan("");
    rd.dPdu = std::nan("");
    return rd;
  }

  const double eta = rho / m.rho0;

  auto cold_branch = [&](double r, double e) -> RawDerivatives {
    RawDerivatives c{0.0, 0.0, 0.0};
    const double e_local = r / m.rho0;
    const double m_local = e_local - 1.0;
    const double om_local = 1.0 + e / (m.u0 * e_local * e_local);

    c.P = (m.a + m.b / om_local) * r * e + m.A * m_local + m.B * m_local * m_local;

    const double dom_drho = -2.0 * e / (m.u0 * e_local * e_local * e_local) * (1.0 / m.rho0);
    c.dPdrho = (m.a + m.b / om_local) * e - m.b * r * e / (om_local * om_local) * dom_drho +
               m.A / m.rho0 + 2.0 * m.B * m_local / m.rho0;

    const double dom_du = 1.0 / (m.u0 * e_local * e_local);
    c.dPdu = (m.a + m.b / om_local) * r - m.b * r * e / (om_local * om_local) * dom_du;
    return c;
  };

  auto hot_branch = [&](double r, double e) -> RawDerivatives {
    RawDerivatives h{0.0, 0.0, 0.0};
    const double e_local = r / m.rho0;
    const double m_local = e_local - 1.0;
    const double om_local = 1.0 + e / (m.u0 * e_local * e_local);
    const double z_local = 1.0 / e_local - 1.0;
    const double exp_az2 = std::exp(-m.alpha * z_local * z_local);
    const double exp_bz = std::exp(-m.beta * z_local);

    h.P = m.a * r * e + (m.b * r * e / om_local + m.A * m_local * exp_bz) * exp_az2;

    const double dom_drho = -2.0 * e / (m.u0 * e_local * e_local * e_local) * (1.0 / m.rho0);
    const double dz_drho = -1.0 / (e_local * e_local * m.rho0);
    const double dom_du = 1.0 / (m.u0 * e_local * e_local);

    const double term = m.b * r * e / om_local + m.A * m_local * exp_bz;

    h.dPdrho = m.a * e +
               (m.b * e / om_local - m.b * r * e / (om_local * om_local) * dom_drho) * exp_az2 +
               term * exp_az2 * (-2.0 * m.alpha * z_local * dz_drho) +
               exp_az2 * (m.A / m.rho0 * exp_bz + m.A * m_local * exp_bz * (-m.beta * dz_drho));

    h.dPdu =
        m.a * r + (m.b * r / om_local - m.b * r * e / (om_local * om_local) * dom_du) * exp_az2;

    return h;
  };

  if (eta >= 1.0 || u <= m.u_iv) {
    rd = cold_branch(rho, u);
  } else if (u >= m.u_cv) {
    rd = hot_branch(rho, u);
  } else {

    const double w = (u - m.u_iv) / (m.u_cv - m.u_iv);
    RawDerivatives cold_rd = cold_branch(rho, u);
    RawDerivatives hot_rd = hot_branch(rho, u);
    rd.P = (1.0 - w) * cold_rd.P + w * hot_rd.P;
    rd.dPdrho = (1.0 - w) * cold_rd.dPdrho + w * hot_rd.dPdrho;
    rd.dPdu =
        (1.0 - w) * cold_rd.dPdu + w * hot_rd.dPdu + (hot_rd.P - cold_rd.P) / (m.u_cv - m.u_iv);
  }

  return rd;
}

EOS_HOSTDEV inline State evaluate(Tillotson m, double rho, double u) {
  State state{0.0, 0.0, 0};

  if (!valid_params(m) || !(rho > 0.0) || !(u >= 0.0) || !std::isfinite(rho) || !std::isfinite(u)) {
    state.pressure = std::nan("");
    state.sound_speed_sq = std::nan("");
    state.flags |= 0x1;
    return state;
  }

  RawDerivatives rd = evaluate_raw(m, rho, u);

  if (!std::isfinite(rd.P) || !std::isfinite(rd.dPdrho) || !std::isfinite(rd.dPdu)) {
    state.pressure = std::nan("");
    state.sound_speed_sq = std::nan("");
    state.flags |= 0x1;
    return state;
  }

  double raw_pressure = rd.P;
  double c_sq = rd.dPdrho + raw_pressure / (rho * rho) * rd.dPdu;

  if (raw_pressure < m.p_min) {
    state.pressure = m.p_min;
    state.flags |= 0x2;
  } else {
    state.pressure = raw_pressure;
  }

  if (!(c_sq > 0.0) || !std::isfinite(c_sq)) {

    if (raw_pressure < m.p_min && m.p_min == 0.0 && std::isfinite(c_sq) && c_sq <= 0.0 &&
        m.vacuum_sound_speed > 0.0) {
      state.sound_speed_sq = m.vacuum_sound_speed * m.vacuum_sound_speed;
      state.flags |= 0x8;
    } else {
      state.sound_speed_sq = c_sq;
      state.flags |= 0x4;
    }
  } else {
    state.sound_speed_sq = c_sq;
  }

  return state;
}

}
}

#ifdef __CUDACC__
#undef EOS_HOSTDEV
#endif
