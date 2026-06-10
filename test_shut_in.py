import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.stdout.reconfigure(encoding='utf-8')

from dca import (
    ArpsModel,
    CurveFitter,
    EURCalculator,
    generate_sample_data,
    load_production_csv,
)


def test_shut_in_basic():
    print("=" * 60)
    print("[TEST 1] 3 shut-in intervals")
    csv_str = generate_sample_data(
        model_type="hyperbolic",
        days=2000,
        qi=800,
        Di=0.0012,
        b=0.55,
        noise_std=60.0,
        shut_in_periods=[(300, 318), (780, 802), (1250, 1265)],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Shut-In Well-01")
    print(f"  Total points: {len(prod.days)}")
    print(f"  Shut-in intervals: {prod.num_shut_in_periods}")
    print(f"  Shut-in days: {prod.total_shut_in_days:.0f}")

    t, q = prod.get_fit_data("oil")
    print(f"  Active points after filter: {len(t)} (removed {len(prod.days) - len(t)})")
    assert len(t) > 100, f"Too few active points: {len(t)}"

    fitter = CurveFitter()
    multi = fitter.fit_all(t, q)

    for mt, r in multi.results.items():
        status = "OK" if r.success else "FAIL"
        cov_flag = "" if r.covariance_valid else " [cov-invalid]"
        print(f"  [{status}] {mt.value:12s}: R2={r.r_squared:.5f}, RMSE={r.rmse:.2f}{cov_flag}")
        if r.success:
            p = r.params_dict()
            for k, v in p.items():
                print(f"      {k} = {v:.6f}")

    best = multi.best_model
    assert best.success, "Best model fit failed!"
    print(f"  Best: {best.model_type.value}, R2={best.r_squared:.5f}")
    return multi, t, q


def test_shut_in_heavy():
    print("=" * 60)
    print("[TEST 2] Heavy frequent shut-ins (equipment maintenance)")
    csv_str = generate_sample_data(
        model_type="hyperbolic",
        days=2500,
        qi=500,
        Di=0.001,
        b=0.7,
        noise_std=80.0,
        shut_in_periods=[
            (100, 115), (350, 370), (500, 505), (650, 680),
            (900, 920), (1100, 1110), (1350, 1380), (1600, 1625),
            (1850, 1870), (2000, 2030), (2200, 2220),
        ],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Heavy Shut-In Well")
    print(f"  Total: {len(prod.days)}, Shut-in: {prod.num_shut_in_periods} periods, {prod.total_shut_in_days:.0f} days")

    t, q = prod.get_fit_data("oil")
    print(f"  Active: {len(t)} (removed {len(prod.days) - len(t)})")
    assert len(t) > 50

    fitter = CurveFitter()
    multi = fitter.fit_all(t, q)

    for mt, r in multi.results.items():
        status = "OK" if r.success else "FAIL"
        print(f"  [{status}] {mt.value:12s}: R2={r.r_squared:.5f}")

    any_success = any(r.success for r in multi.results.values())
    assert any_success, "All models failed!"
    print("  At least one model succeeded")
    return multi, t, q


def test_shut_in_with_negative_noise():
    print("=" * 60)
    print("[TEST 3] Shut-in with micro-negative noise")
    csv_str = generate_sample_data(
        model_type="hyperbolic",
        days=1500,
        qi=1000,
        Di=0.001,
        b=0.6,
        noise_std=70.0,
        shut_in_periods=[(200, 230), (600, 640), (1000, 1020)],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Neg Noise Well")
    t, q = prod.get_fit_data("oil")

    fitter = CurveFitter()
    multi = fitter.fit_all(t, q)
    for mt, r in multi.results.items():
        status = "OK" if r.success else "FAIL"
        print(f"  [{status}] {mt.value:12s}: R2={r.r_squared:.5f}")

    best = multi.best_model
    assert best.success
    print(f"  Best: {best.model_type.value}")
    return multi, t, q


def test_eur_with_shut_in():
    print("=" * 60)
    print("[TEST 4] EUR stability with shut-in data")
    csv_str = generate_sample_data(
        model_type="hyperbolic",
        days=1800,
        qi=900,
        Di=0.001,
        b=0.5,
        shut_in_periods=[(300, 320), (700, 730), (1200, 1215)],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="EUR Test Well")
    t, q = prod.get_fit_data("oil")

    fitter = CurveFitter()
    multi = fitter.fit_all(t, q)
    eur_calc = EURCalculator(economic_limit=5.0, forecast_years=30)

    for mt, fit in multi.results.items():
        if fit.success:
            try:
                eur = eur_calc.calculate(fit, t, q)
                print(f"  [OK] {mt.value:12s}: EUR={eur.eur/1000:.2f} Mbbl, abandon={eur.abandonment_time/365:.1f}yr")
            except Exception as e:
                print(f"  [FAIL] {mt.value:12s}: EUR failed - {e}")

    best = multi.best_model
    if best.success:
        eur = eur_calc.calculate(best, t, q)
        assert eur.eur > 0, "EUR should be positive"
        assert np.isfinite(eur.eur), "EUR should be finite"
        print(f"  Best EUR = {eur.eur/1000:.2f} Mbbl")


def test_exponential_shut_in():
    print("=" * 60)
    print("[TEST 5] Exponential decline + shut-in")
    csv_str = generate_sample_data(
        model_type="exponential",
        days=1200,
        qi=600,
        Di=0.003,
        b=0.0,
        noise_std=30.0,
        shut_in_periods=[(150, 165), (400, 425), (800, 815)],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Exp Shut-In Well")
    t, q = prod.get_fit_data("oil")

    fitter = CurveFitter()
    multi = fitter.fit_all(t, q)
    for mt, r in multi.results.items():
        status = "OK" if r.success else "FAIL"
        print(f"  [{status}] {mt.value:12s}: R2={r.r_squared:.5f}")

    any_success = any(r.success for r in multi.results.values())
    assert any_success
    print("  At least one model succeeded")


def test_harmonic_shut_in():
    print("=" * 60)
    print("[TEST 6] Harmonic decline + shut-in")
    csv_str = generate_sample_data(
        model_type="harmonic",
        days=1500,
        qi=700,
        Di=0.002,
        b=1.0,
        noise_std=40.0,
        shut_in_periods=[(250, 270), (650, 670), (1100, 1120)],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Harmonic Shut-In Well")
    t, q = prod.get_fit_data("oil")

    fitter = CurveFitter()
    multi = fitter.fit_all(t, q)
    for mt, r in multi.results.items():
        status = "OK" if r.success else "FAIL"
        print(f"  [{status}] {mt.value:12s}: R2={r.r_squared:.5f}")

    any_success = any(r.success for r in multi.results.values())
    assert any_success
    print("  At least one model succeeded")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  SHUT-IN DATA PRESSURE TEST")
    print("=" * 60 + "\n")

    try:
        test_shut_in_basic()
        test_shut_in_heavy()
        test_shut_in_with_negative_noise()
        test_eur_with_shut_in()
        test_exponential_shut_in()
        test_harmonic_shut_in()

        print("\n" + "=" * 60)
        print("  ALL SHUT-IN PRESSURE TESTS PASSED!")
        print("  Pipeline no longer crashes on shut-in data.")
        print("=" * 60)
    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
