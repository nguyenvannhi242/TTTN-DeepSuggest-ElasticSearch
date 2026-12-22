"""Pipeline orchestrator for Docker services and data ingestion scripts."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import requests
from dotenv import load_dotenv
from requests.exceptions import ConnectionError

load_dotenv()

ES_HOST_URL = os.getenv("ELASTICSEARCH_HOST", "http://localhost:9200").rstrip("/")
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8001").rstrip("/")
PYTHON_EXE = sys.executable if sys.executable else "python"
SCRIPT_PREPROCESS = "scripts/preprocess_csv.py"
SCRIPT_MERGE = "scripts/merge_extra_categories.py"
SCRIPT_EMBED = "scripts/embed_to_json.py"
SCRIPT_IMPORT = "scripts/import_to_elasticsearch.py"
CATALOG_FILE = os.getenv("PREPROCESSED_JSON_FILE", "data/mock_products.json")
EMBED_CACHE_FILE = os.getenv("EMBEDDED_JSON_FILE", "data/mock_products_with_embedding.json")


def detect_compose_command() -> list[str]:
    """Detect Docker Compose v2 (`docker compose`) with fallback to `docker-compose`."""
    try:
        probe = subprocess.run(
            ["docker", "compose", "version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return ["docker", "compose"]
    except FileNotFoundError:
        pass

    if shutil.which("docker-compose"):
        return ["docker-compose"]

    # Fallback keeps downstream error messaging explicit if neither is installed
    return ["docker-compose"]


def run_command(command: list[str], description: str, exit_on_error: bool = True) -> bool:
    """Execute a subprocess command and log stdout/stderr clearly."""
    print(f"\n🚀 [ĐANG CHẠY] {description}...")
    print(f"   Lệnh: {' '.join(command)}")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        if result.stdout:
            print("   [OUTPUT]:\n---\n" + result.stdout.strip() + "\n---")
        if result.stderr:
            stderr_output = result.stderr.strip()
            if stderr_output and "the attribute `version` is obsolete" not in stderr_output:
                print(f"   [LOG Phụ/Cảnh báo]: {stderr_output}")
        print(f"✅ [THÀNH CÔNG] {description}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ [LỖI NGHIÊM TRỌNG] {description} thất bại.")
        print(f"   Lệnh: {' '.join(e.cmd)}")
        print(f"   Exit Code: {e.returncode}")
        if e.stdout:
            print(f"   STDOUT: {e.stdout.strip()}")
        if e.stderr:
            print(f"   STDERR: {e.stderr.strip()}")
        if exit_on_error:
            raise
        return False
    except FileNotFoundError:
        print(f"❌ [LỖI] Không tìm thấy lệnh: {command[0]}.")
        if exit_on_error:
            raise
        return False


def wait_for_elasticsearch(url: str, timeout: int) -> bool:
    """Poll Elasticsearch cluster health until yellow/green or timeout."""
    print(f"⏱️ [ĐANG CHỜ] Elasticsearch tại {url} (timeout: {timeout}s)...")
    start_time = time.time()
    health_url = f"{url.rstrip('/')}/_cluster/health?wait_for_status=yellow&timeout=5s"
    while True:
        try:
            response = requests.get(health_url, timeout=10)
            response.raise_for_status()
            health = response.json().get("status")
            if health in ("yellow", "green"):
                print(f"\n✅ [SẴN SÀNG] Elasticsearch ({health}) sau {time.time() - start_time:.2f}s!")
                return True
            print(f" ({health})", end="", flush=True)
        except ConnectionError:
            print("c", end="", flush=True)
        except requests.Timeout:
            print("t", end="", flush=True)
        except requests.RequestException as e:
            status_code = e.response.status_code if e.response is not None else "N/A"
            print(f" E({status_code})", end="", flush=True)
        except Exception as e:
            print(f"\n   ⚠️ Lỗi polling ES: {e}")

        if time.time() - start_time > timeout:
            print(f"\n❌ [LỖI] Hết {timeout}s chờ Elasticsearch.")
            return False

        print(".", end="", flush=True)
        time.sleep(3)


def wait_for_backend(url: str, timeout: int) -> bool:
    """Poll backend `/health` endpoint until HTTP 200 or timeout."""
    print(f"⏱️ [ĐANG CHỜ] Backend API tại {url}/health (timeout: {timeout}s)...")
    start_time = time.time()
    health_url = f"{url.rstrip('/')}/health"
    while True:
        try:
            response = requests.get(health_url, timeout=10)
            response.raise_for_status()
            print(f"\n✅ [SẴN SÀNG] Backend API sau {time.time() - start_time:.2f}s!")
            return True
        except ConnectionError:
            print("c", end="", flush=True)
        except requests.Timeout:
            print("t", end="", flush=True)
        except requests.RequestException as e:
            status_code = e.response.status_code if e.response is not None else "N/A"
            print(f" E({status_code})", end="", flush=True)
        except Exception as e:
            print(f"\n   ⚠️ Lỗi polling Backend: {e}")

        if time.time() - start_time > timeout:
            print(f"\n❌ [LỖI] Hết {timeout}s chờ Backend API.")
            return False

        print(".", end="", flush=True)
        time.sleep(3)


def load_product_ids(path: str) -> set[str]:
    """Return the set of product IDs stored in a catalog JSON file."""
    with open(path, encoding="utf-8-sig") as fh:
        return {str(item.get("id")) for item in json.load(fh)}


def rebuild_catalog() -> None:
    """Rebuild the full catalog in a staging file, then swap it in atomically.

    ``preprocess_csv.py`` alone only yields the base categories without brand/spec
    fields, so ``merge_extra_categories.py`` must always follow. The current catalog
    is left untouched if any step fails or the rebuild would drop products.
    """
    staging_file = f"{CATALOG_FILE}.staging"
    try:
        run_command(
            [PYTHON_EXE, SCRIPT_PREPROCESS, "--output-json", staging_file],
            "📑 (1/3) Preprocess",
        )
        run_command(
            [PYTHON_EXE, SCRIPT_MERGE, "--catalog", staging_file],
            "🧩 (1/3) Gộp danh mục mở rộng, làm sạch, gán hãng & thông số",
        )
        if os.path.exists(CATALOG_FILE):
            missing = load_product_ids(CATALOG_FILE) - load_product_ids(staging_file)
            if missing:
                raise RuntimeError(
                    f"Catalog dựng lại thiếu {len(missing)} sản phẩm so với '{CATALOG_FILE}' "
                    f"(ví dụ: {', '.join(sorted(missing)[:5])}). Đã giữ nguyên file cũ. "
                    "Nếu chủ đích bỏ các sản phẩm này, hãy xóa file cũ rồi chạy lại."
                )
        os.replace(staging_file, CATALOG_FILE)
    finally:
        if os.path.exists(staging_file):
            os.remove(staging_file)


def setup_argparse() -> argparse.Namespace:
    """Define and parse CLI arguments for the orchestrator."""
    parser = argparse.ArgumentParser(
        description="Script điều phối tổng.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    docker_group = parser.add_argument_group("Docker")
    docker_group.add_argument("--no-docker", action="store_true", help="Bỏ qua các lệnh Docker.")
    docker_group.add_argument(
        "--skip-build",
        action="store_true",
        help="Bỏ qua docker compose build (nếu image đã tồn tại).",
    )
    docker_group.add_argument(
        "--stop-after",
        choices=["down", "down-v"],
        nargs="?",
        const="down",
        help="Chạy 'docker compose down [-v]' sau khi xong.",
    )
    docker_group.add_argument(
        "--timeout-es", type=int, default=180, help="Thời gian chờ ES (giây)."
    )
    docker_group.add_argument(
        "--wait-backend",
        action="store_true",
        help="Chờ Backend API (/health) sẵn sàng sau khi khởi động Docker.",
    )
    docker_group.add_argument(
        "--timeout-backend",
        type=int,
        default=180,
        help="Thời gian chờ Backend API (giây).",
    )
    docker_group.add_argument(
        "--prune-docker",
        action="store_true",
        help="Chạy 'docker image prune -f' (chỉ xóa dangling image, không xóa image dự án khác).",
    )

    pipeline_group = parser.add_argument_group("Pipeline")
    pipeline_group.add_argument("--skip-preprocess", action="store_true", help="Bỏ qua preprocess.")
    pipeline_group.add_argument("--only-preprocess", action="store_true", help="Chỉ chạy preprocess.")
    pipeline_group.add_argument("--skip-embed", action="store_true", help="Bỏ qua embedding.")
    pipeline_group.add_argument("--only-embed", action="store_true", help="Chỉ chạy embedding.")
    pipeline_group.add_argument("--force-embed", action="store_true", help="Ép tạo lại embedding.")
    return parser.parse_args()


def print_total_time(start_time: float) -> None:
    """Print elapsed runtime for the orchestrator."""
    print(f"⏱️ Tổng thời gian: {time.time() - start_time:.2f} giây")


def main() -> int:
    """Run the end-to-end Docker + data pipeline orchestrator and return an exit code."""
    args = setup_argparse()
    start_pipeline_time = time.time()
    exit_code = 0
    compose_cmd: list[str] | None = None

    print("=" * 50 + "\n--- 🚀 BẮT ĐẦU QUY TRÌNH ORCHESTRATOR ---\n" + "=" * 50)

    try:
        if args.force_embed:
            print("🔥 [FORCE-EMBED] Đang xóa cache embedding...")
            if os.path.exists(EMBED_CACHE_FILE):
                try:
                    os.remove(EMBED_CACHE_FILE)
                    print(f"   ✅ Đã xóa: {EMBED_CACHE_FILE}")
                except OSError as e:
                    print(f"   ⚠️ Lỗi xóa cache: {e}")
            else:
                print(f"   ℹ️ Cache không tồn tại: {EMBED_CACHE_FILE}")

        if not args.no_docker:
            compose_cmd = detect_compose_command()
            compose_str = " ".join(compose_cmd)
            print(f"\n--- Bước 1: Khởi động Docker ({compose_str}) ---")
            if not args.skip_build:
                run_command(compose_cmd + ["build"], "🏗️  Build Docker images")
            else:
                print(f"🚫 [BỎ QUA] {compose_str} build (--skip-build).")

            run_command(compose_cmd + ["up", "-d"], "🐳 Khởi động Docker containers")

            if not wait_for_elasticsearch(ES_HOST_URL, args.timeout_es):
                print(f"❌ ES không sẵn sàng. Kiểm tra logs: {compose_str} logs elasticsearch")
                exit_code = 1
                return exit_code

            if args.wait_backend and not wait_for_backend(BACKEND_URL, args.timeout_backend):
                print(f"❌ Backend không sẵn sàng. Kiểm tra logs: {compose_str} logs backend")
                exit_code = 1
                return exit_code
        else:
            print("🚫 [BỎ QUA] Docker.")
            print("   Kiểm tra kết nối ES...")
            try:
                requests.get(ES_HOST_URL, timeout=5).raise_for_status()
            except Exception as e:
                print(f"   ⚠️ Lỗi kết nối ES: {e}")

        print("\n--- Bước 2: Chạy Data Pipeline ---")
        if not args.skip_preprocess:
            rebuild_catalog()
        else:
            print("🚫 [BỎ QUA] Preprocess.")
        if args.only_preprocess:
            return exit_code

        if not args.skip_embed:
            run_command([PYTHON_EXE, SCRIPT_EMBED], "🧠 (2/3) Embedding")
        else:
            print("🚫 [BỎ QUA] Embedding.")
        if args.only_embed:
            return exit_code

        print("⏩ (3/3) Chạy Import...")
        run_command([PYTHON_EXE, SCRIPT_IMPORT], "🚚 (3/3) Import to ES")

        print("\n" + "=" * 50 + "\n--- 🎉 QUY TRÌNH HOÀN TẤT THÀNH CÔNG ---\n" + "=" * 50)

    except KeyboardInterrupt:
        exit_code = 130
        print("\n" + "=" * 50 + "\n--- ❌ LỖI: KeyboardInterrupt ---")
        print("   Lý do: Người dùng hủy (Ctrl+C).")
        print("=" * 50)
    except Exception as e:
        exit_code = 1
        print("\n" + "=" * 50 + f"\n--- ❌ LỖI: {type(e).__name__} ---")
        print(f"   Lý do: {e}")
        print("=" * 50)
    finally:
        print("\n" + "=" * 50 + "\n--- 🧹 DỌN DẸP (NẾU CẦN) ---\n" + "=" * 50)
        if args.stop_after and not args.no_docker:
            cmd_base = compose_cmd if compose_cmd is not None else detect_compose_command()
            print(f"⏳ Yêu cầu tắt Docker (--stop-after {args.stop_after})...")
            cmd = cmd_base + ["down"] + (["-v"] if args.stop_after == "down-v" else [])
            run_command(cmd, "🛑 Tắt Docker", exit_on_error=False)
        if args.prune_docker:
            print("⏳ Yêu cầu dọn dẹp dangling images (--prune-docker)...")
            run_command(
                ["docker", "image", "prune", "-f"],
                "🗑️ Dọn dẹp dangling Docker images",
                exit_on_error=False,
            )
        print("--- ✅ DỌN DẸP HOÀN TẤT ---")
        print_total_time(start_pipeline_time)
        print("=" * 50)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
