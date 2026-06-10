"""
快速验证核心 DCA 算法模块是否正常工作
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from dca import (
    ArpsModel,
    CurveFitter,
    EURCalculator,
    generate_sample_data,
    load_production_csv,
    exponential_decline,
    hyperbolic_decline,
    harmonic_decline,
)


def test_arps_models():
    print("=" * 50)
    print("✅ 测试 Arps 递减方程...")
    t = np.linspace(0, 1000, 100)
    qi, Di, b = 1000.0, 0.002, 0.5

    q_exp = exponential_decline(t, qi, Di)
    q_hyp = hyperbolic_decline(t, qi, Di, b)
    q_har = harmonic_decline(t, qi, Di)

    assert q_exp[0] == qi
    assert q_hyp[0] == qi
    assert q_har[0] == qi
    assert np.all(np.diff(q_exp) < 0)
    assert np.all(np.diff(q_hyp) < 0)
    assert np.all(np.diff(q_har) < 0)
    print(f"  指数递减: t=0 -> {q_exp[0]:.1f}, t=1000 -> {q_exp[-1]:.1f}")
    print(f"  双曲线递减: t=0 -> {q_hyp[0]:.1f}, t=1000 -> {q_hyp[-1]:.1f}")
    print(f"  调和递减: t=0 -> {q_har[0]:.1f}, t=1000 -> {q_har[-1]:.1f}")
    print("  ✔ Arps 方程测试通过")


def test_curve_fitting():
    print("=" * 50)
    print("✅ 测试非线性曲线拟合...")
    csv_str = generate_sample_data(model_type="hyperbolic", days=1500, qi=800, Di=0.0012, b=0.55)
    prod = load_production_csv(csv_content=csv_str, well_name="Test-Well")

    print(f"  加载数据: {prod.total_days} 天, {len(prod.days)} 条记录")
    print(f"  最高产量: {np.nanmax(prod.oil_rate):.1f} bbl/d")

    fitter = CurveFitter()
    result = fitter.fit_single(prod.days, prod.oil_rate, ArpsModel.HYPERBOLIC)

    assert result.success, f"拟合失败: {result.message}"
    print(f"  ✔ 双曲线拟合成功")
    print(f"    qi = {result.params[0]:.2f} (真实值 800)")
    print(f"    Di = {result.params[1]:.6f} (真实值 0.0012)")
    print(f"    b  = {result.params[2]:.4f} (真实值 0.55)")
    print(f"    R² = {result.r_squared:.6f}")
    print(f"    RMSE = {result.rmse:.2f}")

    multi = fitter.fit_all(prod.days, prod.oil_rate)
    best = multi.best_model
    print(f"  最佳模型: {best.model_type.value}, R²={best.r_squared:.6f}")
    return prod, multi


def test_eur_calculation(prod, multi):
    print("=" * 50)
    print("✅ 测试 EUR 可采储量计算...")

    eur_calc = EURCalculator(economic_limit=5.0, forecast_years=30)
    best = multi.best_model
    eur_result = eur_calc.calculate(best, prod.days, prod.oil_rate)

    print(f"  EUR (总): {eur_result.eur:,.0f} bbl = {eur_result.eur/1000:.2f} Mbbl")
    print(f"  历史产量: {eur_result.eur_historical:,.0f} bbl")
    print(f"  未来预测: {eur_result.eur_forecast:,.0f} bbl")
    print(f"  经济极限: {eur_result.economic_limit:.1f} bbl/d")
    print(f"  废弃时间: {eur_result.abandonment_time:.0f} 天 = {eur_result.abandonment_time/365:.1f} 年")
    print(f"  预测剩余: {eur_result.forecast_days} 天")
    assert eur_result.eur > 0
    assert eur_result.abandonment_time > prod.total_days
    print("  ✔ EUR 计算通过")


def test_all_models_eur(prod, multi):
    print("=" * 50)
    print("✅ 测试全部三种模型 EUR 对比...")
    eur_calc = EURCalculator(economic_limit=5.0, forecast_years=30)
    for mt, fit in multi.results.items():
        try:
            eur = eur_calc.calculate(fit, prod.days, prod.oil_rate)
            print(f"  {mt.value:12s}: EUR={eur.eur/1000:8.2f} Mbbl, R²={fit.r_squared:.5f}")
        except Exception as e:
            print(f"  {mt.value:12s}: 失败 - {e}")
    print("  ✔ 全部模型 EUR 计算完成")


if __name__ == "__main__":
    print("\n" + "🛢️  " * 20)
    print("   油田递减曲线分析 (DCA) - 核心算法验证")
    print("🛢️  " * 20 + "\n")

    try:
        test_arps_models()
        prod, multi = test_curve_fitting()
        test_eur_calculation(prod, multi)
        test_all_models_eur(prod, multi)

        print("\n" + "✅" * 30)
        print("  🎉 全部算法验证通过！可以启动 Dash 应用了。")
        print("✅" * 30)
    except Exception as e:
        print(f"\n❌ 验证失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
