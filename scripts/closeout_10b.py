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


def md(df, dec):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append("—" if pd.isna(v) else (f"{v:.{dec[c]}f}" if c in dec else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


r10 = Path((B / "live_10b_standin/latest_run.txt").read_text().strip())
m10 = json.loads((r10 / "manifest.json").read_text()); assert m10["status"] == "complete" and not m10.get("limit")
c10 = sorted((B / "cost_10b").glob("run_*"))[-1]
smoke = sorted((B / "live_10b_standin").glob("smoke_*"))[-1]
cost_txt = (c10 / "SEND_BACK.txt").read_text().split("TABLE 1")[0].strip()

T1 = pd.read_csv(c10 / "table_measured.csv"); T2 = pd.read_csv(c10 / "table_scenarios.csv")
t1 = T1[["policy_id", "replay_quality", "share_live", "mean_total_s", "ci_lo", "ci_hi", "p95_total_s", "diff_vs_AT_s",
         "d_lo", "d_hi", "teacher_tok_per_req", "break_even_ms_per_tok"]]
d1 = {"replay_quality": 3, "share_live": 3, "mean_total_s": 2, "ci_lo": 2, "ci_hi": 2, "p95_total_s": 2, "diff_vs_AT_s": 2,
      "d_lo": 2, "d_hi": 2, "teacher_tok_per_req": 0, "break_even_ms_per_tok": 1}
d2 = {c: 2 for c in T2.columns if c != "policy_id"}

files = {"collect_script": ROOT / "scripts/collect_standin_teacher_10b.py", "cost_script": ROOT / "scripts/cost_10b_standin.py",
         "runtime_teacher_v3": ROOT / "src/generation/runtime_teacher_v3.py", "teacher_client": ROOT / "src/models/teacher_client.py",
         "models_config": ROOT / "configs/models.yaml", "generation_config": ROOT / "configs/generation.yaml",
         "smoke_results": smoke / "results.jsonl", "smoke_send_back": smoke / "SEND_BACK.txt",
         "full_results": r10 / "results.jsonl", "full_load": r10 / "load.jsonl", "full_manifest": r10 / "manifest.json",
         "full_send_back": r10 / "SEND_BACK.txt", "cost_table_measured": c10 / "table_measured.csv",
         "cost_table_scenarios": c10 / "table_scenarios.csv", "cost_plot": c10 / "quality_vs_latency.png",
         "cost_manifest": c10 / "manifest.json", "cost_send_back": c10 / "SEND_BACK.txt"}
hashes = {k: {"path": str(v), "sha256": sha(v)} for k, v in files.items() if v.exists()}
HASH = "\n".join(["| Артефакт | SHA256 |", "|---|---|"] + [f"| {k} | `{v['sha256']}` |" for k, v in hashes.items()])

ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
out = B / "live_10b_standin" / f"closeout_{ts}"; out.mkdir(parents=True)
json.dump({"experiment": "10B", "status": "complete", "created_utc": ts, "standin_run": str(r10), "cost_run": str(c10),
           "requests": 1975, "teacher": "stand-in qwen3.8-27b @ localhost:8039 (historical teacher: Qwen3-32B)",
           "judge_called": False, "quality_source": "replay (historical 32B, weak_v1)", "winner_selected": False,
           "service_backend_integration_verified": False, "overall_parity_verified": False, "artifacts": hashes},
          open(out / "closeout_manifest.json", "w"), indent=2)

REP = """# Эксперимент 10B: stand-in teacher и измеренная стоимость маршрутизации

Дата закрытия: @@TS@@ (UTC). Статус: **complete**.

## 1. Статус и границы

- Исходный teacher (Qwen3-32B, vLLM) недоступен. Вместо него использована модель qwen3.8-27b на localhost:8039 (stand-in).
- Решения политик берутся из живого прогона 10A (37 политик, 1975 запросов, замороженные модели и пороги). Политики, пороги и обучение не менялись.
- Качество **не измерялось**: колонка качества взята из replay эксперимента 9 (исторические ответы 32B, метки `weak_v1`). Судья не вызывался.
- Время и токены teacher измерены на stand-in. Это измерение стоимости, а не подтверждение качества и не проверка service backend.
- Не подтверждено: интеграция с service backend, overall parity, качество живых ответов. Победитель не объявлялся.

## 2. Метод сбора

- Клиент: `MeasuredTeacherV3` (`src/generation/runtime_teacher_v3.py`) на базе `TeacherClient`: без кэша, со счётчиком попыток, параметры вызова как в истории (`max_new_tokens=512`, `temperature=0`, `top_p=1.0`, `stop`).
- Промпты собраны теми же `messages(...)`, `include_history` и `system_prompt` из `generation.yaml`, что и исторические. Использованы 1975 запросов из 10A.
- Qwen3.8 игнорирует мягкий переключатель `/no_think` и пишет блок рассуждения. Поэтому к промпту дописан пустой блок `<think>\\n\\n</think>\\n\\n` при сохранённом `/no_think`. Исторические ответы 32B все начинаются с этого же пустого блока, так что формат совпадает. В сохранённый `text` блок добавлен, сырой ответ лежит в `text_raw`.
- Два рабочих потока (как в истории), по клиенту на поток, запись каждого ответа с `fsync`, resume. Порядок запросов случайный (seed 42), снимки нагрузки `/metrics` каждые 10 запросов.
- Детерминизм: при temperature 0 два вызова одного промпта дали разные тексты (батчинг vLLM), поэтому повтор сбора не воспроизведёт ответы бит-в-бит.

### Смоук (32 запроса)

```
@@SMOKE@@
```

Смоук шёл при высокой нагрузке сервера (около 52 мс на токен, 13 с на запрос при двух потоках), поэтому проекция 7 часов для полного прогона не сбылась.

### Полный прогон

```
@@FULL@@
```

## 3. Нагрузка и скорость teacher

```
@@COST_HEAD@@
```

Скорость на одном сервере менялась в 3–5 раз в зависимости от чужой нагрузки: около 9.6 мс на токен при не более чем двух одновременных запросах и 32–35 мс на токен при трёх и более. Исторический 32B: около 40 мс на токен. Поэтому, помимо измеренного сценария, рассчитаны сценарии с фиксированной скоростью teacher (10.5, 20, 40.5 и 52.2 мс на токен), а время вызова равно сумме накладных расходов и произведения скорости на число выходных токенов.

## 4. Стоимость политик

### Таблица 1. Измеренное время stand-in

Качество взято из replay (32B). 95% интервалы: кластерный bootstrap по `prompt_id`, 1000 draws, seed 42. `diff_vs_AT_s` — разность со средним always_teacher (отрицательная значит быстрее). `break_even_ms_per_tok` — скорость teacher, выше которой политика быстрее always_teacher.

@@T1@@

### Таблица 2. Средняя полная задержка (с) при разной скорости teacher

@@T2@@

## 5. Выводы

1. Интеграция сбора работает: 1975 из 1975 ответов, ошибок нет, одна повторная попытка, рассуждения в ответах нет.
2. Stand-in многословнее исторического 32B: в среднем 367 токенов против 337, а в лимит 512 упёрлись 49.4% ответов против 34.6%.
3. При равной доле teacher direct-политики на BE-признаках быстрее cascade и hybrid при любой скорости teacher. Разница создаётся генерацией student для запросов, ушедших к teacher, и от скорости teacher не зависит. Например, при доле около 0.5 cascade_A медленнее direct_LR_BE на 3.2 с (измеренный сценарий) при приросте качества +0.021 по replay. Этот прирост мы не смогли статистически отделить от нуля.
4. Относительно always_teacher выигрыш по времени зависит от скорости teacher. В измеренной смеси direct BE быстрее always_teacher, а в быстром режиме (около 10 мс на токен) ни одна политика не быстрее: вызов teacher занимает около 4 с, а генерация student около 6 с. При скорости исторического 32B direct на доле 0.5 быстрее always_teacher на 4.3–4.8 с.
5. Выгода маршрутизации в быстром режиме остаётся в токенах teacher: direct_LR_BE при доле 0.5 отправляет teacher около 291 токена на запрос против 554, то есть примерно на 48% меньше.
6. Признаки неопределённости (U) не окупаются: варианты BEU медленнее BE на 0.4–0.5 с без прироста качества на test.
7. Победитель формально не выбирался, различия по качеству лежат в пределах неопределённости.

## 6. Ограничения

- Stand-in не исходный teacher: скорость, длина ответов и доля обрезки отличаются. Выводы про время относятся к stand-in и к сценариям, а не к 32B.
- Качество и время получены из разных источников (replay с 32B и измерение со stand-in).
- Сервер общий, нагрузка непостоянна. Интервалы bootstrap учитывают только разброс по запросам, но не повторяемость прогона во времени.
- Student измерялся на HF eager с batch 1 (около 6 с на генерацию). В vLLM он был бы заметно быстрее, и абсолютные выводы про время изменились бы, а относительные (цена потраченной генерации) сократились бы.
- Один проход по 1975 запросам, без параллельной нагрузки и без спекулятивного запуска student и teacher.
- `SERVICE_BACKEND_INTEGRATION_VERIFIED` и `OVERALL_PARITY_VERIFIED` остаются False.

## 7. Артефакты

@@HASH@@
"""
rep = (REP.replace("@@TS@@", ts).replace("@@SMOKE@@", (smoke / "SEND_BACK.txt").read_text().strip())
       .replace("@@FULL@@", (r10 / "SEND_BACK.txt").read_text().strip()).replace("@@COST_HEAD@@", cost_txt)
       .replace("@@T1@@", md(t1, d1)).replace("@@T2@@", md(T2, d2)).replace("@@HASH@@", HASH))
(out / "REPORT_10B.md").write_text(rep)
print("CLOSEOUT:", out); print("OK:", (out / "REPORT_10B.md").stat().st_size, "bytes;", len(hashes), "hashed artifacts")