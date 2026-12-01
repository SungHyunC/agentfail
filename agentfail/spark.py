"""SparkSession factory with portable defaults (Windows, macOS, Linux)."""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

from .config import REPO_ROOT, Paths, load_config, unfs

WINFS_CLASS = "agentfail.hadoop.WinLocalFileSystem"
WINFS_JAR = "agentfail-winfs.jar"


def spark_path(p: str | Path) -> str:
    """Absolute path string that Spark/Hadoop accept on every OS.

    Hadoop parses path strings as *unescaped* URIs, so no percent-encoding here.
    Accepts paths produced by config.fs() (\\\\?\\-prefixed) too.
    """
    s = Path(unfs(p)).as_posix()
    return "file:///" + s if os.name == "nt" else s


def _pyspark_jars_dir() -> Path:
    import pyspark

    return Path(pyspark.__file__).parent / "jars"


def _find_java_home() -> str | None:
    if os.environ.get("JAVA_HOME"):
        return os.environ["JAVA_HOME"]
    for cand in sorted(glob.glob(str(Path.home() / ".agentfail" / "jdk-*")), reverse=True):
        if (Path(cand) / "bin").is_dir():
            return cand
    return None


def prepare_environment(cfg: dict | None = None) -> None:
    """Process environment inherited by the driver JVM and every Python worker."""
    cfg = cfg or load_config()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    # Workers must be able to import agentfail (pandas UDFs, applyInPandas).
    root = str(REPO_ROOT)
    current = os.environ.get("PYTHONPATH", "")
    if root not in current.split(os.pathsep):
        os.environ["PYTHONPATH"] = root + (os.pathsep + current if current else "")
    java_home = _find_java_home()
    if java_home:
        os.environ["JAVA_HOME"] = java_home
    # GPU policy: only the configured device is visible to anything we launch.
    device = (cfg.get("gpu") or {}).get("device")
    if device is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)


def get_spark(app: str = "agentfail", master: str | None = None, cfg: dict | None = None,
              conf: dict | None = None, fresh: bool = False):
    """Returns a SparkSession configured from configs/pipeline.yaml.

    fresh=True stops any running session first (needed to change `master`,
    e.g. local[1] .. local[8] in the scaling study).
    """
    import warnings

    from pyspark.sql import SparkSession

    # applyInPandas with a functools.partial cannot infer its eval type from type hints and
    # warns with the partial's repr, which prints the whole configuration into the log.
    warnings.filterwarnings("ignore", message="Cannot infer the eval type from type hints")
    cfg = cfg or load_config()
    prepare_environment(cfg)
    if fresh:
        active = SparkSession.getActiveSession()
        if active is not None:
            active.stop()

    sc = cfg["spark"]
    master = master or os.environ.get("AGENTFAIL_SPARK_MASTER") or sc.get("master", "local[*]")
    retries = int(sc.get("task_retries", 4))
    if retries > 1 and master.startswith("local[") and "," not in master:
        # local[n] gives every task a single attempt; local[n,r] retries transient failures
        # (e.g. a Python worker launch refused by Windows Smart App Control) instead of
        # failing a multi-hour job.
        master = f"{master[:-1]},{retries}]"
    log4j = REPO_ROOT / "conf" / "log4j2.properties"

    settings = {
        "spark.driver.memory": sc.get("driver_memory", "8g"),
        "spark.sql.shuffle.partitions": str(sc.get("shuffle_partitions", 64)),
        "spark.sql.files.maxPartitionBytes": str(sc.get("max_partition_bytes", "64m")),
        "spark.sql.session.timeZone": "UTC",
        "spark.sql.ansi.enabled": "false",
        "spark.sql.parquet.compression.codec": "zstd",
        "spark.sql.execution.arrow.pyspark.enabled": "true",
        "spark.ui.showConsoleProgress": "false",
        "spark.driver.extraJavaOptions": f"-Dlog4j2.configurationFile={log4j.resolve().as_uri()}",
    }
    if sc.get("local_dir"):
        # Shuffle/spill scratch space. Keep it short on Windows: PySpark creates temp
        # files there with Python APIs that fail past MAX_PATH (260 characters).
        local_dir = Path(sc["local_dir"]).expanduser()
        local_dir.mkdir(parents=True, exist_ok=True)
        settings["spark.local.dir"] = str(local_dir)
    if os.name == "nt" and (_pyspark_jars_dir() / WINFS_JAR).exists():
        # Lets Spark write files on Windows without winutils.exe (see tools/winfs).
        settings["spark.hadoop.fs.file.impl"] = WINFS_CLASS
    settings.update({k: str(v) for k, v in (sc.get("extra") or {}).items()})
    settings.update({k: str(v) for k, v in (conf or {}).items()})

    builder = SparkSession.builder.appName(app).master(master)
    for key, value in settings.items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
