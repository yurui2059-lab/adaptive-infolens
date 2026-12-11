"""Project a verified OneStop archive into a compact, unmodified analytical view."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/onestop/ia_Paragraph.csv.zip"
OUT = ROOT / "data/processed"
HASH = "4a4f20f5e469476eb955045084024fc97c623b2dbd2732516a68a649518e3808"
COLUMNS = [
    "participant_id", "trial_index", "article_batch", "article_id", "paragraph_id",
    "difficulty_level", "question_preview", "repeated_reading_trial", "practice_trial",
    "IA_ID", "IA_LABEL", "IA_SKIP", "IA_FIRST_FIX_PROGRESSIVE", "IA_FIRST_RUN_DWELL_TIME",
    "IA_DWELL_TIME", "IA_FIXATION_COUNT", "gpt2_surprisal", "word_length",
    "word_length_no_punctuation", "wordfreq_frequency", "subtlex_frequency",
]
DTYPES = {c:"int16" for c in ["trial_index","article_batch","article_id","paragraph_id","IA_ID",
                             "IA_SKIP","IA_FIXATION_COUNT","word_length","word_length_no_punctuation"]}
DTYPES.update({c:"float32" for c in ["IA_FIRST_FIX_PROGRESSIVE","IA_FIRST_RUN_DWELL_TIME","IA_DWELL_TIME",
                                     "gpt2_surprisal","wordfreq_frequency","subtlex_frequency"]})
DTYPES.update({c:"string" for c in ["participant_id","difficulty_level","IA_LABEL"]})
DTYPES.update({c:"bool" for c in ["question_preview","repeated_reading_trial","practice_trial"]})


def prepare():
    with RAW.open("rb") as source:
        assert hashlib.file_digest(source,"sha256").hexdigest() == HASH
    OUT.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    target = OUT / "onestop_words.parquet"
    pending = OUT / "onestop_words.parquet.part"
    with zipfile.ZipFile(RAW) as archive, archive.open("ia_Paragraph.csv") as source:
        writer = None
        try:
            for chunk in pd.read_csv(source, usecols=COLUMNS, dtype=DTYPES, chunksize=50000,
                                     keep_default_na=False, na_values=[".",""]):
                counts["raw"] += len(chunk)
                counts["practice"] += int(chunk.practice_trial.sum())
                chunk = chunk.loc[~chunk.practice_trial].drop(columns="practice_trial").copy()
                counts["formal"] += len(chunk)
                assert chunk.IA_SKIP.isin([0,1]).all()
                chunk["first_pass_fixation"] = chunk.IA_SKIP.eq(0)
                chunk["punctuation_present"] = chunk.word_length.gt(chunk.word_length_no_punctuation)
                positive = chunk.IA_FIRST_RUN_DWELL_TIME.gt(0)
                primary = chunk.first_pass_fixation & positive
                counts["first_pass_fixated"] += int(chunk.first_pass_fixation.sum())
                counts["first_pass_skipped"] += int((~chunk.first_pass_fixation).sum())
                counts["positive_first_run"] += int(positive.sum())
                counts["conditional_first_pass"] += int(primary.sum())
                counts["skipped_later_fixated"] += int((~chunk.first_pass_fixation & positive).sum())
                counts["undefined_first_pass_duration"] += int((chunk.first_pass_fixation & ~positive).sum())
                counts["progressive_positive"] += int((primary & chunk.IA_FIRST_FIX_PROGRESSIVE.eq(1)).sum())
                counts["first_run_above_2000_ms"] += int((primary & chunk.IA_FIRST_RUN_DWELL_TIME.gt(2000)).sum())
                chunk["conditional_ms"] = chunk.IA_FIRST_RUN_DWELL_TIME.where(primary)
                chunk["effort_ms"] = chunk.conditional_ms.where(chunk.first_pass_fixation, 0)
                table = pa.Table.from_pandas(chunk, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(pending, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
    assert counts["raw"] == counts["practice"] + counts["formal"]
    assert counts["formal"] == counts["first_pass_fixated"] + counts["first_pass_skipped"]
    pending.replace(target)
    (OUT / "sample_flow.json").write_text(json.dumps(dict(counts), indent=2))
    print(json.dumps(dict(counts), indent=2))


if __name__ == "__main__":
    prepare()
