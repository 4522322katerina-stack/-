import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Earth / constants (SI)
# -----------------------------
MU_EARTH = 3.986004418e14          # m^3/s^2
OMEGA_EARTH = 7.2921150e-5         # rad/s

# WGS-84 ellipsoid
WGS84_A = 6378137.0                # semi-major axis (m)
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2 - WGS84_F) # eccentricity^2


# -----------------------------
# CubeSat geometry helpers
# -----------------------------
def cubesat_dims_m(units_u: int, config: str = "1xUx1x1") -> tuple[float, float, float]:
    """
    Returns (a,b,c) box dimensions in meters.
    Default assumes a 1U cross-section 10cm x 10cm and length scales with U: 10cm * U.
    Common larger form factors (e.g., 6U 10x20x30 cm) can be selected via config.
    """
    u = int(units_u)
    if u <= 0:
        raise ValueError("units_u must be >= 1")

    config = config.lower().strip()
    # Default "stick": 10 x 10 x (10*U) cm
    if config in ("default", "1xux1x1", "stick"):
        return 0.10, 0.10, 0.10 * u

    # Common standardized examples (one of typical variants)
    if config in ("6u_10x20x30", "6u"):
        if u != 6:
            raise ValueError("config 6U_10x20x30 expects units_u=6")
        return 0.10, 0.20, 0.30

    if config in ("3u", "3u_10x10x30"):
        if u != 3:
            raise ValueError("config 3U expects units_u=3")
        return 0.10, 0.10, 0.30

    if config in ("2u", "2u_10x10x20"):
        if u != 2:
            raise ValueError("config 2U expects units_u=2")
        return 0.10, 0.10, 0.20

    raise ValueError(f"Unknown config: {config}")


def projected_area_m2(a: float, b: float, c: float, attitude: str = "random") -> float:
    """
    attitude:
      - "face_min": smallest face (min(ab, ac, bc))
      - "face_max": largest face (max(ab, ac, bc))
      - "random": mean projected area for random tumbling (Cauchy): A_mean = S/4 = (ab+ac+bc)/2
    """
    ab, ac, bc = a * b, a * c, b * c
    attitude = attitude.lower().strip()

    if attitude in ("face_min", "min"):
        return min(ab, ac, bc)
    if attitude in ("face_max", "max", "worst"):
        return max(ab, ac, bc)
    if attitude in ("random", "tumbling", "avg"):
        return 0.5 * (ab + ac + bc)

    raise ValueError(f"Unknown attitude: {attitude}")


# -----------------------------
# Atmosphere density model (thermosphere-like, tuned for LEO)
# -----------------------------
@dataclass
class SolarActivity:
    name: str
    f107: float     # daily F10.7
    f107a: float    # 81-day mean
    ap: float       # geomagnetic index (0..100 typical)


def day_of_year(dt: datetime) -> int:
    return int(dt.timetuple().tm_yday)


def wgs84_radius_at_lat(lat_rad: float) -> float:
    """
    Prime vertical radius of curvature (approx local Earth radius) at geodetic latitude.
    Used here as a reasonable 'Earth radius at latitude' for simple orbit geometry.
    """
    sinp = math.sin(lat_rad)
    denom = math.sqrt(1.0 - WGS84_E2 * sinp * sinp)
    return WGS84_A / denom


def density_thermosphere(h_m: float, dt: datetime, lat_rad: float, lst_hours: float, sa: SolarActivity) -> float:
    """
    Returns atmospheric mass density rho [kg/m^3] for ~100..700 km.
    Self-contained empirical model:
      - baseline density vs altitude (log-linear interpolation)
      - solar/geomagnetic scaling via F10.7 and Ap
      - seasonal + diurnal modulation
    This is NOT MSIS/JB2008, but gives physically reasonable magnitudes/trends for parametric studies.

    Inputs:
      h_m: geometric altitude above reference ellipsoid radius [m]
      dt: datetime (UTC recommended)
      lat_rad: geodetic latitude [rad]
      lst_hours: local solar time [0..24)
      sa: SolarActivity
    """
    h_km = h_m / 1000.0
    if h_km < 80:
        # below 80 km our model isn't intended; clamp to avoid nonsense
        h_km = 80.0
    if h_km > 1000:
        h_km = 1000.0

    # Baseline densities (moderate solar) — typical order-of-magnitude values for LEO.
    # Altitudes in km, rho in kg/m^3.
    alt = np.array([100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000], dtype=float)
    rho = np.array([5e-7, 2e-8, 2e-9, 6e-10, 3e-10, 7e-11, 2.5e-11, 9e-12, 3.7e-12,
                    1.6e-12, 7.5e-13, 2.3e-13, 9e-14, 4e-14, 2e-14, 1e-14], dtype=float)

    # log-linear interpolate baseline
    log_rho = np.interp(h_km, alt, np.log(rho))
    rho0 = float(np.exp(log_rho))

    # Solar activity scaling:
    # Density in thermosphere rises strongly with solar EUV; F10.7 is a proxy.
    # Keep scaling moderate-to-strong but bounded to avoid runaway.
    f = max(50.0, min(300.0, float(sa.f107)))
    fa = max(50.0, min(300.0, float(sa.f107a)))
    ap = max(0.0, min(200.0, float(sa.ap)))

    # Use combined flux proxy
    flux = 0.5 * (f + fa)  # smooth
    # Exponential-ish response (bounded)
    k_flux = 0.012  # per sfu sensitivity (tuned)
    k_ap = 0.018    # per Ap sensitivity (tuned)
    scale = math.exp(k_flux * (flux - 140.0)) * math.exp(k_ap * (ap - 15.0))
    scale = max(0.15, min(25.0, scale))

    # Seasonal modulation (day-of-year)
    doy = day_of_year(dt)
    seasonal = 1.0 + 0.10 * math.sin(2.0 * math.pi * (doy - 100) / 365.25)

    # Diurnal bulge: maximum around ~14:00 local solar time in thermosphere
    # LST in hours -> phase
    diurnal = 1.0 + 0.25 * math.cos(2.0 * math.pi * (lst_hours - 14.0) / 24.0)

    # Latitude effect (very simplified): slightly higher density near equator in this toy model
    lat_factor = 1.0 + 0.05 * math.cos(lat_rad) ** 2

    rho_out = rho0 * scale * seasonal * diurnal * lat_factor

    # sanity clamp: typical LEO densities
    rho_out = max(1e-16, min(1e-5, rho_out))
    return rho_out


# -----------------------------
# Orbit decay simulator (circular approx)
# -----------------------------
@dataclass
class CubeSat:
    mass_kg: float
    units_u: int
    cd: float = 2.2
    config: str = "default"
    attitude: str = "random"  # "random", "face_max", "face_min"


@dataclass
class OrbitCase:
    h0_km: float = 400.0
    i_deg: float = 51.6            # inclination affects v_rel vs co-rotation (approx)
    lat_deg: float = 0.0           # representative latitude for density & Earth radius
    lon_deg: float = 0.0           # representative longitude for LST
    reentry_km: float = 100.0
    dt_seconds: float = 30.0       # integration step
    max_days: float = 3650.0       # hard cap to avoid infinite loops


def mean_motion(a_m: float) -> float:
    return math.sqrt(MU_EARTH / (a_m ** 3))


def simulate_decay(cubesat: CubeSat, orbit: OrbitCase, start_dt_utc: datetime, sa: SolarActivity):
    """
    Returns:
      t_days: numpy array
      h_km: numpy array
      lifetime_days: float
    """
    if start_dt_utc.tzinfo is None:
        start_dt_utc = start_dt_utc.replace(tzinfo=timezone.utc)

    a_box, b_box, c_box = cubesat_dims_m(cubesat.units_u, cubesat.config)
    A = projected_area_m2(a_box, b_box, c_box, cubesat.attitude)
    m = float(cubesat.mass_kg)
    cd = float(cubesat.cd)
    B = cd * A / m  # [m^2/kg]

    if m <= 0 or A <= 0 or cd <= 0:
        raise ValueError("Mass, area and Cd must be positive.")

    lat = math.radians(orbit.lat_deg)
    lon = math.radians(orbit.lon_deg)
    inc = math.radians(orbit.i_deg)

    Re_local = wgs84_radius_at_lat(lat)

    h = orbit.h0_km * 1000.0
    a = Re_local + h
    h_re = orbit.reentry_km * 1000.0

    dt = float(orbit.dt_seconds)
    max_steps = int((orbit.max_days * 86400.0) / dt) + 1

    t_list = [0.0]
    h_list = [h / 1000.0]

    # Integration loop (explicit Euler; small dt recommended)
    current_dt = start_dt_utc
    for k in range(1, max_steps + 1):
        # Basic orbital speed (circular)
        v_orb = math.sqrt(MU_EARTH / a)

        # Atmosphere co-rotation speed at latitude
        v_atm = OMEGA_EARTH * a * math.cos(lat)

        # Approx average relative speed magnitude; includes inclination effect in a simple way:
        # prograde orbit sees reduced v_rel due to co-rotation; polar sees ~full v_orb
        # Use vector difference with angle ~inc between orbital velocity and eastward atmosphere.
        v_rel = math.sqrt(max(0.0, v_orb * v_orb + v_atm * v_atm - 2.0 * v_orb * v_atm * math.cos(inc)))

        # local solar time approximation from longitude and UTC
        # LST ≈ UT(hours) + lon(deg)/15
        ut_hours = (current_dt.hour + current_dt.minute / 60.0 + current_dt.second / 3600.0)
        lst = (ut_hours + math.degrees(lon) / 15.0) % 24.0

        rho = density_thermosphere(h, current_dt, lat, lst, sa)

        # da/dt for circular orbit; include (v_rel/v)^3 correction
        v_ratio3 = (v_rel / v_orb) ** 3 if v_orb > 0 else 1.0
        da_dt = - rho * math.sqrt(MU_EARTH * a) * B * v_ratio3

        # Step
        a_new = a + da_dt * dt
        # Prevent numerical collapse
        if a_new < Re_local + 80e3:
            a_new = Re_local + 80e3

        a = a_new
        h = a - Re_local

        t = k * dt
        t_list.append(t / 86400.0)
        h_list.append(h / 1000.0)

        current_dt = start_dt_utc + timedelta(seconds=t)

        if h <= h_re:
            break

        # basic sanity stop if decay stalls (very high altitude, tiny rho)
        if k % int(max(1, (3600 / dt))) == 0:  # hourly check
            if h > 1500e3:
                break

    t_days = np.array(t_list, dtype=float)
    h_km = np.array(h_list, dtype=float)
    lifetime_days = float(t_days[-1])
    return t_days, h_km, lifetime_days, A, B


# -----------------------------
# Plotting / experiments
# -----------------------------
def run_solar_sweep_example():
    # Example CubeSat: 1U, 1.33 kg
    sat = CubeSat(
        mass_kg=1.33,
        units_u=1,
        cd=2.2,
        config="default",
        attitude="random",   # try "face_max" if you want worst-case drag
    )

    orb = OrbitCase(
        h0_km=450.0,
        i_deg=51.6,
        lat_deg=0.0,
        lon_deg=0.0,
        reentry_km=100.0,
        dt_seconds=30.0,
        max_days=3650.0
    )

    start_dt = datetime(2026, 2, 18, 0, 0, 0, tzinfo=timezone.utc)

    scenarios = [
        SolarActivity("Low",  f107=70,  f107a=70,  ap=4),
        SolarActivity("Nominal", f107=119, f107a=119, ap=7),
        SolarActivity("Mid",  f107=140, f107a=140, ap=15),
        SolarActivity("High", f107=200, f107a=200, ap=30),
        SolarActivity("Storm", f107=200, f107a=200, ap=80),
    ]

    results = []

    plt.figure(figsize=(10, 6))
    for sa in scenarios:
        t_days, h_km, life_days, A, B = simulate_decay(sat, orb, start_dt, sa)
        results.append((sa, life_days))
        plt.plot(t_days, h_km, label=f"{sa.name}: life={life_days/365.25:.2f} y")

    plt.axhline(orb.reentry_km, color="k", linewidth=1, linestyle="--", label="Reentry threshold")
    plt.title("CubeSat orbit decay (altitude vs time)")
    plt.xlabel("Time [days]")
    plt.ylabel("Altitude [km]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    # Lifetime bar/line plot
    plt.figure(figsize=(8, 4.8))
    names = [sa.name for sa, _ in results]
    lifes_years = [life/365.25 for _, life in results]
    plt.bar(names, lifes_years)
    plt.title("Lifetime vs solar activity scenario")
    plt.ylabel("Lifetime [years]")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    # Print numeric summary
    print("=== Summary ===")
    print(f"Mass = {sat.mass_kg} kg, Units = {sat.units_u}U, Cd = {sat.cd}")
    a_box, b_box, c_box = cubesat_dims_m(sat.units_u, sat.config)
    A = projected_area_m2(a_box, b_box, c_box, sat.attitude)
    print(f"Dimensions [m] = ({a_box:.3f}, {b_box:.3f}, {c_box:.3f}), attitude='{sat.attitude}'")
    print(f"Projected area A ≈ {A:.6f} m^2, ballistic coef m/(CdA) ≈ {sat.mass_kg/(sat.cd*A):.1f} kg/m^2")
    for sa, life_days in results:
        print(f"{sa.name:>6s}: {life_days:.1f} days = {life_days/365.25:.2f} years  (F10.7={sa.f107}, Ap={sa.ap})")

    plt.show()


if __name__ == "__main__":
    run_solar_sweep_example()
