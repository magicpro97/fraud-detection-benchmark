
from pathlib import Path
import re

IN = Path("report.md")
OUTDIR = Path("build/paper")
OUTDIR.mkdir(parents=True, exist_ok=True)
OUT = OUTDIR / "report.tex"

def md_to_tex(md: str) -> str:
    lines = md.splitlines()
    tex = []
    in_itemize = False
    in_code = False
    tex.append("% Auto-generated from report.md")
    for line in lines:
        if line.strip().startswith("```"):
            if not in_code:
                tex.append("\begin{verbatim}")
                in_code = True
            else:
                tex.append("\end{verbatim}")
                in_code = False
            continue
        if in_code:
            tex.append(line); continue
        if line.startswith("### "): tex.append("\subsubsection{"+line[4:].strip()+"}"); continue
        if line.startswith("## "): tex.append("\subsection{"+line[3:].strip()+"}"); continue
        if line.startswith("# "): tex.append("\section{"+line[2:].strip()+"}"); continue
        if line.strip().startswith("- "):
            if not in_itemize: tex.append("\begin{itemize}"); in_itemize=True
            tex.append("\item "+line.strip()[2:]); continue
        else:
            if in_itemize: tex.append("\end{itemize}"); in_itemize=False
        if re.match(r"^\s*\|.*\|\s*$", line):
            if not tex or not tex[-1].startswith("\begin{verbatim}"): tex.append("\begin{verbatim}")
            tex.append(line); continue
        if tex and tex[-1].startswith("\begin{verbatim}") and not line.strip():
            tex.append("\end{verbatim}"); continue
        tex.append(line)
    if in_itemize: tex.append("\end{itemize}")
    if in_code: tex.append("\end{verbatim}")
    return "\n".join(tex)

def main():
    content = IN.read_text(encoding="utf-8") if IN.exists() else "# Report\nNo report.md found."
    (OUT).write_text(md_to_tex(content), encoding="utf-8")
    print("[report-tex] Wrote", OUT)

if __name__ == "__main__":
    main()
