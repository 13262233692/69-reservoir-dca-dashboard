"""
贝叶斯 MCMC 概率预测功能验证测试
"""
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, str(Path(__file__).parent))

from dca import (
    ArpsModel,
    BayesianDCAModel,
    CurveFitter,
    EURCalculator,
    generate_sample_data,
    load_production_csv,
)


def test_basic_mcmc():
    print("=" * 60)
    print("[TEST 1] 基础 MCMC 采样（含关井期数据）")
    csv_str = generate_sample_data(
        model_type="hyperbolic",
        days=1500,
        qi=800,
        Di=0.0012,
        b=0.55,
        noise_std=60.0,
        shut_in_periods=[(300, 318), (780, 802), (1250, 1265)],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="MCMC Test-01")
    t, q = prod.get_fit_data("oil")
    print(f"  有效数据点: {len(t)} (原始 {len(prod.days)}, 关井 {len(prod.days) - len(t)})")

    model = BayesianDCAModel(
        model_type=ArpsModel.HYPERBOLIC,
        economic_limit=5.0,
        forecast_years=30,
    )
    result = model.fit_predict(
        t_data=t, q_data=q,
        draws=300, tune=200, chains=2,
        target_accept=0.9, random_seed=42,
    )

    print(f"  采样成功: {result.success}")
    print(f"  采样方法: {result.method}")
    print(f"  消息: {result.message}")
    print(f"  后验样本数: {len(result.posterior_samples.get('qi', []))}")

    assert result.success, f"MCMC 采样失败: {result.message}"
    assert result.eur_p50 > 0, "EUR P50 应为正值"
    assert result.eur_p10 > result.eur_p50, "EUR P10 (乐观) 应大于 P50"
    assert result.eur_p50 > result.eur_p90, "EUR P50 应大于 P90 (悲观)"
    assert np.all(result.q_p10 >= result.q_p90 - 1e-6), "产量 P10 应 >= P90"

    print(f"  EUR P10 (乐观) = {result.eur_p10/1000:.2f} Mbbl")
    print(f"  EUR P50 (中值) = {result.eur_p50/1000:.2f} Mbbl")
    print(f"  EUR P90 (悲观) = {result.eur_p90/1000:.2f} Mbbl")

    ps = result.posterior_samples
    if "qi" in ps:
        print(f"  qi P10/P50/P90: {np.percentile(ps['qi'],10):.1f} / {np.percentile(ps['qi'],50):.1f} / {np.percentile(ps['qi'],90):.1f}")
    if "Di" in ps:
        print(f"  Di P10/P50/P90: {np.percentile(ps['Di'],10):.6f} / {np.percentile(ps['Di'],50):.6f} / {np.percentile(ps['Di'],90):.6f}")
    if "b" in ps:
        print(f"  b  P10/P50/P90: {np.percentile(ps['b'],10):.4f} / {np.percentile(ps['b'],50):.4f} / {np.percentile(ps['b'],90):.4f}")

    if result.trace_summary:
        print(f"  Trace summary: {result.trace_summary}")
    print("  [PASS] 基础 MCMC 验证通过")
    return result


def test_deterministic_vs_bayesian():
    print("=" * 60)
    print("[TEST 2] 确定性 vs 贝叶斯 EUR 对比")
    csv_str = generate_sample_data(
        model_type="hyperbolic", days=1800, qi=900, Di=0.001, b=0.5,
        noise_std=50.0,
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Compare Well")
    t, q = prod.get_fit_data("oil")

    fitter = CurveFitter()
    multi = fitter.fit_all(t, q)
    best = multi.best_model
    eur_calc = EURCalculator(economic_limit=5.0, forecast_years=30)
    eur_det = eur_calc.calculate(best, t, q)
    print(f"  确定性最佳: {best.model_type.value}, EUR = {eur_det.eur/1000:.2f} Mbbl")

    bayes = BayesianDCAModel(economic_limit=5.0, forecast_years=30)
    result = bayes.fit_predict(t, q, draws=200, tune=150, chains=2, random_seed=42)
    print(f"  贝叶斯 P50: EUR = {result.eur_p50/1000:.2f} Mbbl")
    print(f"  贝叶斯 P10-P90 区间: [{result.eur_p90/1000:.2f}, {result.eur_p10/1000:.2f}] Mbbl")

    ratio = result.eur_p50 / eur_det.eur if eur_det.eur > 0 else 0
    print(f"  比值 P50/确定性 = {ratio:.3f}")
    assert 0.5 < ratio < 2.0, "贝叶斯 P50 与确定性结果偏离过大"
    print("  [PASS] 确定性 vs 贝叶斯一致性验证通过")


def test_heavy_shut_in_bayesian():
    print("=" * 60)
    print("[TEST 3] 频繁关井数据的贝叶斯稳定性")
    csv_str = generate_sample_data(
        model_type="hyperbolic", days=2500, qi=500, Di=0.001, b=0.7,
        noise_std=80.0,
        shut_in_periods=[
            (100, 115), (350, 370), (500, 505), (650, 680),
            (900, 920), (1100, 1110), (1350, 1380), (1600, 1625),
            (1850, 1870), (2000, 2030), (2200, 2220),
        ],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Heavy Shut-In Bayes")
    t, q = prod.get_fit_data("oil")
    print(f"  有效点/总点数 = {len(t)}/{len(prod.days)}")
    assert len(t) > 50, "有效点太少"

    bayes = BayesianDCAModel(economic_limit=5.0, forecast_years=30)
    result = bayes.fit_predict(t, q, draws=300, tune=200, chains=2, random_seed=42)
    print(f"  成功: {result.success}, 方法: {result.method}")
    print(f"  EUR P50 = {result.eur_p50/1000:.2f} Mbbl")
    assert result.success
    print("  [PASS] 频繁关井数据贝叶斯验证通过")


def test_exponential_bayesian():
    print("=" * 60)
    print("[TEST 4] 指数递减数据的贝叶斯拟合")
    csv_str = generate_sample_data(
        model_type="exponential", days=1200, qi=600, Di=0.003, b=0.0,
        noise_std=30.0, shut_in_periods=[(150, 165), (400, 425), (800, 815)],
    )
    prod = load_production_csv(csv_content=csv_str, well_name="Exp Bayes")
    t, q = prod.get_fit_data("oil")

    bayes = BayesianDCAModel(economic_limit=5.0, forecast_years=30)
    result = bayes.fit_predict(t, q, draws=300, tune=200, chains=2, random_seed=42)
    print(f"  成功: {result.success}")
    assert result.success

    b_med = np.percentile(result.posterior_samples["b"], 50)
    print(f"  b 后验中位 = {b_med:.4f} (指数递减真值 b~0)")
    print(f"  EUR P50 = {result.eur_p50/1000:.2f} Mbbl")
    print("  [PASS] 指数递减贝叶斯验证通过")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  BAYESIAN MCMC PROBABILISTIC FORECASTING TEST")
    print("=" * 60 + "\n")

    try:
        test_basic_mcmc()
        test_deterministic_vs_bayesian()
        test_heavy_shut_in_bayesian()
        test_exponential_bayesian()

        print("\n" + "=" * 60)
        print("  ALL BAYESIAN TESTS PASSED!")
        print("=" * 60)
    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
