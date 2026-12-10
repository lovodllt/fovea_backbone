"""Parallel class reduction using unchanged author preprocessing, evalRes and VOCap."""

import argparse, hashlib, concurrent.futures, json, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat

HERE = Path(__file__).resolve().parent


def quote(x):
    return "'" + str(x).replace("'", "''") + "'"


def command(expr):
    return subprocess.run(
        ["octave", "--no-gui", "--quiet", "--eval", expr],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--ap-only", action="store_true")
    p.add_argument("--fast-integral", action="store_true")
    p.add_argument("--per-sequence", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if not 1 <= a.workers <= 4:
        raise ValueError("workers 1..4")
    t = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="vid-author-") as tmp:
        tmp = Path(tmp)
        shared = tmp / "preprocessed.mat"
        author = HERE / "author_vid_b5712fb"
        # Reuse the exact same empty-sequence handling and author preprocessing as entry.
        prepare = (
            f"addpath({quote(HERE)}); addpath({quote(author)}); D={quote(a.data)}; P={quote(a.predictions)}; "
            "g=fullfile(D,'annotations'); q=fullfile(D,'sequences'); f=dir(fullfile(g,'*.txt')); names={f.name}'; allgt=cell(1,numel(names)); alldet=cell(1,numel(names)); "
            "for i=1:numel(names); z=fullfile(P,names{i}); if ~exist(z,'file'), error('missing result'); end; e=dir(z); "
            "if e.bytes>0 && ~isempty(strtrim(fileread(z))), [G,T]=saveAnnoRes(g,P,q,1,names(i)); allgt{i}=G{1}; alldet{i}=T{1}; "
            "else, raw=load(fullfile(g,names{i})); img=imread(fullfile(q,names{i}(1:end-4),'0000001.jpg')); "
            "[G,T]=dropObjectsInIgr(raw,zeros(0,10),size(img,1),size(img,2)); o=G(:,7); G(o==0,7)=1; G(o==1,7)=0; allgt{i}=G; alldet{i}=reshape(T,0,10); end; end; "
            f"save('-mat7-binary',{quote(shared)},'allgt','alldet');"
        )
        if a.fast_integral:
            prepare = f"addpath({quote(HERE/'compat_fast')},'-begin'); " + prepare
            prepare = prepare.replace(
                "addpath(" + quote(author) + ");",
                "addpath("
                + quote(author)
                + ",'-end'); assert(strcmp(which('createIntImg'),"
                + quote(HERE / "compat_fast/createIntImg.m")
                + "));",
            )
        command(prepare)

        def run_class(c):
            out = tmp / f"class_{c}.mat"
            command(
                f"addpath({quote(HERE)}); addpath({quote(author)}); "
                f"vid_class_score({quote(shared)},{c},{quote(out)},{int(a.ap_only)},{int(a.per_sequence)});"
            )
            return loadmat(out)

        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            results = list(pool.map(run_class, range(1, 11)))
        weights = np.array([int(v["weight"].item()) for v in results])
        den = int(weights.sum())
        if not den:
            raise ValueError("no author evalClass")
        ap = sum(weights[i] * results[i]["ap"].reshape(-1) for i in range(10)) / den
        ar = sum(weights[i] * results[i]["ar"] for i in range(10)) / den
        result = {
            "AP": float(ap.mean()),
            "AP50": float(ap[0]),
            "AP75": float(ap[5]),
            "AR1": float(ar[:, 0].mean()),
            "AR10": float(ar[:, 1].mean()),
            "AR100": float(ar[:, 2].mean()),
            "AR500": float(ar[:, 3].mean()),
            "author_evalClass_sequence_weights": weights.tolist(),
            "workers": a.workers,
            "elapsed_seconds": time.monotonic() - t,
            "scope": "class-parallel equivalent author scoring; no average of per-sequence AP",
        }
        if a.ap_only:
            for key in ("AR1", "AR10", "AR100"):
                result.pop(key)
        if a.per_sequence:
            names = sorted(path.stem for path in (a.data / "annotations").glob("*.txt"))
            seq_ap = sum(value["seq_ap"] for value in results)
            seq_weights = sum(value["seq_weight"].reshape(-1) for value in results)
            if len(names) != len(seq_weights) or sum(seq_weights) != den:
                raise ValueError("Author sequence weights differ from the pooled scoring setup")
            result["per_sequence"] = {
                name: (
                    {"AP": float(row.mean() / weight), "AP50": float(row[0] / weight),
                     "AP75": float(row[5] / weight)}
                    if weight else {"AP": None, "AP50": None, "AP75": None}
                )
                for name, row, weight in zip(names, seq_ap, seq_weights, strict=True)
            }
        result["author_commit"] = (author / "COMMIT").read_text().strip()
        result["predictions_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(a.predictions.glob("*.txt"))
        }
        result["gt_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((a.data / "annotations").glob("*.txt"))
        }
        result["integral_path"] = (
            "validated equivalent cumsum" if a.fast_integral else "author createIntImg"
        )
        if a.fast_integral:
            result["integral_sha256"] = hashlib.sha256(
                (HERE / "compat_fast/createIntImg.m").read_bytes()
            ).hexdigest()
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
