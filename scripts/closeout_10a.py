import hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT)
B = ROOT / "artifacts/benchmark_v3"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


live = Path((B / "live_10a/latest_run.txt").read_text().strip())
lm = json.loads((live / "manifest.json").read_text())
assert lm["status"] == "complete" and not lm.get("limit")
cost = sorted((B / "modeled_cost").glob("run_*"))[-1]
cm = json.loads((cost / "manifest.json").read_text())
freeze = ROOT / "artifacts/freeze/test_replay_v3/freeze_20261124T195750_229766Z/frozen.json"
S = pd.read_csv(cost / "modeled_cost.csv")

ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
out = B / "live_10a" / f"closeout_{ts}"; out.mkdir(parents=True)

files = {"freeze": freeze, "live_manifest": live / "manifest.json", "live_requests": live / "requests.parquet",
         "live_policy_runs": live / "policy_runs.parquet", "live_send_back": live / "SEND_BACK.txt",
         "cost_table": cost / "modeled_cost.csv", "cost_manifest": cost / "manifest.json",
         "cost_plot": cost / "quality_vs_latency.png", "cost_send_back": cost / "SEND_BACK.txt"}
hashes = {k: {"path": str(v), "sha256": sha(v)} for k, v in files.items() if v.exists()}
json.dump({"experiment": "10A", "status": "complete", "created_utc": ts, "live_run": str(live), "cost_run": str(cost),
           "requests": 1975, "policies": 37, "teacher_api_called": False, "teacher_backend": "explicit_stub",
           "teacher_time": "modeled", "service_backend_integration_verified": False,
           "overall_parity_verified": False, "winner_selected": False, "artifacts": hashes},
          open(out / "closeout_manifest.json", "w"), indent=2)

T = S.copy()
for c in ["replay_quality", "share_replay", "share_live", "student_gen_frac"]:
    T[c] = T[c].round(3)
for c in ["mean_total_s", "ci_lo", "ci_hi", "p95_total_s"]:
    T[c] = T[c].round(2)
T["teacher_tok_per_req"] = T["teacher_tok_per_req"].round(0).astype(int)
T = T[["policy_id", "replay_quality", "share_replay", "share_live", "mean_total_s", "ci_lo", "ci_hi",
       "p95_total_s", "student_gen_frac", "teacher_tok_per_req"]]
H = ["| Артефакт | SHA256 |", "|---|---|"] + [f"| {k} | `{v['sha256']}` |" for k, v in hashes.items()]

rep = f"""# Эксперимент 10A: live student-side и модельная стоимость

Дата закрытия: {ts} (UTC). Статус: **complete**.

## 1. Статус и границы

- Frozen policy set: 37 политик (28 candidate, 9 architectural controls), freeze разрешает только offline test replay.
- Live-прогон: 1975 запросов, 73075 строк политик, teacher не вызывался (`explicit_stub`).
- Время teacher в итоговых таблицах **модельное**.
- Не подтверждено: интеграция с service backend, overall parity, качество живых ответов. Победитель не объявлялся.

## 2. Проверки корректности

- Расхождений prompt-only решений с replay: 0 из 41076.
- Максимальная разница прямых скоров с replay: 0.0.
- Совпадение решений после генерации с replay: 0.933 (информационно: новый sample).
- Тексты идентичны историческим: 0.198. Доля finish=length: 0.160.

## 3. Время student-стороны (мс на запрос)

| Стадия | Среднее | Медиана | p95 |
|---|---|---|---|
| base | 1.0 | 0.8 | 2.5 |
| embedding | 6.8 | 6.6 | 8.2 |
| uncertainty | 497.6 | 299.6 | 1600.5 |
| generation | 6064.4 | 5048.9 | 12931.0 |
| scoring | 64.4 | 51.4 | 135.8 |

Пик памяти GPU: 11.7 ГиБ в среднем, 12.8 ГиБ максимум.

## 4. Модель времени teacher

- Линейная модель по входным и выходным токенам, обучена на 1166 некэшированных вызовах.
- Кросс-проверка (5 фолдов): R2 = {cm['cv_r2']:.3f}, MAE = {cm['cv_mae_ms']/1000:.2f} с.
- Для некэшированных строк использовано наблюдаемое время, для кэшированных (809) предсказанное.
- Кэшированные строки короче некэшированных (медиана входных токенов 69 против 137), поэтому прямое среднее по ним неприменимо.
- Полная задержка = время student-стороны + доля teacher x время teacher.

## 5. Полная таблица (качество по replay, доли и задержка по live)

{md(T)}

95% интервалы: кластерный bootstrap по prompt_id, 1000 draws, seed 42. Качество оценено по историческим ответам.

## 6. Выводы

1. Генерация student занимает около 98% времени student-стороны. Gate и scoring пренебрежимо малы.
2. При сопоставимой доле teacher cascade и hybrid медленнее direct на 3-5 с на запрос из-за генерации student для запросов, ушедших к teacher. Эта разница не зависит от модели времени teacher.
3. Direct по задержке лежит на линии случайного смешивания always_student и always_teacher, а по качеству выше неё.
4. При доле около 0.5 cascade_A не дешевле always_teacher, а при 0.8 медленнее (17.5 с против 14.1 с).
5. Выигрыш cascade_A и hybrid_A по качеству над direct BE около 0.02 при доле около 0.5 и не отделим от нуля статистически. При доле 0.8 direct_Ridge_BE не хуже.
6. Uncertainty-признаки добавляют в среднем 0.5 с на запрос без выигрыша по качеству на test.

## 7. Ограничения

- Время teacher оценено по историческим вызовам (concurrency 2, запрос logprobs); реальное может отличаться.
- Качество живых ответов не измерено: новые sample отличаются от исторических.
- Последовательные запросы, параллельная нагрузка не оценивалась. Спекулятивный параллельный запуск student и teacher не оценивался.
- Следующий этап (10B) требует доступного teacher.

## 8. Артефакты

{chr(10).join(H)}
"""
(out / "REPORT_10A.md").write_text(rep)
print("CLOSEOUT:", out)
print("OK:", (out / "REPORT_10A.md").stat().st_size, "bytes;", len(hashes), "hashed artifacts")
