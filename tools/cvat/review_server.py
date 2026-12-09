"""Private review page served under the existing CVAT session path."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http import HTTPStatus
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from apply_review import Dataset, DatasetBuild, ReviewError, StaleReview, read_json, signature
from review_reference import ReviewReferences


ROOT = Path(__file__).resolve().parent
HOST = "sykim.tail671b6e.ts.net"
ORIGIN = "https://" + HOST
PREFIX = "/codeit-ai-engineer/projects/ai16-pill-detection/cvat"
CVAT = os.environ.get("CVAT_INTERNAL", "http://traefik:8080")
JOB = read_json(ROOT / "work/task.json")
DATA_ROOT = Path(os.environ["DATA_ROOT"])
MANIFEST = read_json(ROOT / "work/import/manifest.json")
DATASET = Dataset(DATA_ROOT, MANIFEST)
REFERENCES = ReviewReferences(DATA_ROOT, DATASET.images)
FILES = {
    "/review/": ("review.html", "text/html; charset=utf-8"),
    "/review/review.css": ("review.css", "text/css; charset=utf-8"),
    "/review/review.js": ("review.js", "text/javascript; charset=utf-8"),
}


class SessionRequired(Exception):
    pass


def extra_plan(source):
    if source is None:
        raise ReviewError("수정본을 먼저 확정해 주세요.")
    if not (DATA_ROOT / "yolo-extra" / "split.json").is_file():
        raise ReviewError("기준 확장 데이터셋을 찾을 수 없습니다.")
    approvals = DATASET.confirmed_approvals(source)
    target = DatasetBuild(DATA_ROOT, MANIFEST, baseline="yolo-extra")
    current = target.publication()
    plan = {
        "revision": signature([source["id"], target.fingerprint, current]),
        "dataset": current,
        "approved_count": len(approvals["images"]),
        "can_finalize": not current or current["id"] != source["id"] or current.get("baseline") != target.fingerprint,
        **target.planned_counts(approvals["images"]),
    }
    return target, approvals, plan


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        if args and "?" in self.path:
            return
        super().log_message(format, *args)

    def respond(self, status, body, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def respond_json(self, status, value):
        self.respond(status, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def cvat(self, route):
        headers = {"Host": HOST, "X-Forwarded-Proto": "https", "Accept": "*/*"}
        for header in ("Cookie", "Authorization"):
            if self.headers.get(header):
                headers[header] = self.headers[header]
        try:
            with urlopen(Request(CVAT + "/api" + route, headers=headers), timeout=8) as response:
                return json.load(response)
        except HTTPError as err:
            self.log_error("CVAT API %s returned %d", route.split("?", 1)[0], err.code)
            if err.code in (401, 403):
                raise SessionRequired from err
            raise ReviewError("CVAT 작업 정보를 읽을 수 없습니다.") from err
        except (URLError, TimeoutError) as err:
            raise ReviewError("CVAT에 연결할 수 없습니다. 잠시 뒤 다시 시도해 주세요.") from err

    def require_session(self):
        if self.cvat("/users/self")["username"] != "pillbox4":
            raise SessionRequired

    def payload(self, status):
        for row in status["rows"]:
            row["assistance"] = REFERENCES.assistance(row)
        try:
            _, _, extra = extra_plan(status["dataset"])
        except ReviewError as error:
            extra = {"can_finalize": False, "error": str(error)}
        except (OSError, ValueError, KeyError) as error:
            self.log_error("Failed to read the extra dataset plan: %s", error)
            extra = {"can_finalize": False, "error": "확장 데이터셋과 검수 기록을 확인해 주세요."}
        return dict(status, names=DATASET.names, job=JOB["job_id"], extra=extra)

    def handle_api(self, operation):
        try:
            self.require_session()
            result = operation()
        except SessionRequired:
            self.respond_json(HTTPStatus.UNAUTHORIZED, {"error": "pillbox4 계정으로 로그인해 주세요."})
        except StaleReview as err:
            self.respond_json(HTTPStatus.CONFLICT, {"error": str(err)})
        except (ReviewError, ValueError) as err:
            self.respond_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
        except OSError:
            self.respond_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "서버의 데이터 파일을 처리하지 못했습니다."})
            raise
        else:
            self.respond_json(HTTPStatus.OK, result)

    def reference_image(self, image_id):
        try:
            self.require_session()
            path = REFERENCES.files.get(image_id)
            if path is None:
                raise FileNotFoundError
            body = path.read_bytes()
        except SessionRequired:
            self.respond_json(HTTPStatus.UNAUTHORIZED, {"error": "pillbox4 계정으로 로그인해 주세요."})
        except ReviewError as err:
            self.respond_json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
        except FileNotFoundError:
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "참고 사진을 찾을 수 없습니다."})
        else:
            self.respond(HTTPStatus.OK, body, "image/png")

    def do_GET(self):
        route = urlsplit(self.path).path
        if route in FILES:
            filename, mime = FILES[route]
            self.respond(HTTPStatus.OK, (ROOT / filename).read_bytes(), mime)
        elif route == "/review/api/status":
            self.handle_api(self.status)
        elif route.startswith("/review/api/reference/"):
            self.reference_image(route.removeprefix("/review/api/reference/"))
        else:
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "요청한 경로가 없습니다."})

    def do_POST(self):
        route = urlsplit(self.path).path
        action = route.rsplit("/", 1)[-1]
        if route not in {"/review/api/apply", "/review/api/hold", "/review/api/finalize", "/review/api/finalize-extra"}:
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "요청한 경로가 없습니다."})
        elif self.headers.get("Origin") != ORIGIN or self.headers.get_content_type() != "application/json":
            self.respond_json(HTTPStatus.FORBIDDEN, {"error": "검수 페이지에서 다시 요청해 주세요."})
        else:
            self.handle_api(lambda: self.publish(action))

    def status(self):
        with DATASET.lock(shared=True):
            saved = DATASET.saved(self.cvat, JOB["job_id"], JOB["task_id"])
            return self.payload(DATASET.status(saved))

    def publish(self, action):
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= 16384:
            raise ReviewError("요청 크기가 올바르지 않습니다.")
        body = json.loads(self.rfile.read(length))
        if not isinstance(body, dict) or not isinstance(body.get("revision"), str):
            raise ReviewError("변경 목록을 다시 불러와 주세요.")
        ids = body.get("images", [])
        if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
            raise ReviewError("이미지 선택 값이 올바르지 않습니다.")
        with DATASET.lock():
            saved = DATASET.saved(self.cvat, JOB["job_id"], JOB["task_id"])
            if action == "finalize-extra":
                source = DATASET.publication()
                target, approvals, plan = extra_plan(source)
                if body["revision"] != plan["revision"]:
                    raise StaleReview("수정본 또는 확장 데이터셋이 달라졌습니다. 최신 상태를 다시 확인해 주세요.")
                if not plan["can_finalize"]:
                    raise ReviewError("이 검수 기록의 확장 수정본은 이미 확정되었습니다.")
                target.finalize(approvals, source["held_images"])
                return self.payload(DATASET.status(saved))
            return self.payload(DATASET.publish(saved, body["revision"], ids, action))


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8081), Handler).serve_forever()
