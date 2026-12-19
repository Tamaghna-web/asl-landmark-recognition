from pathlib import Path
import shutil

app_path = Path("app/streamlit_cnn_app.py")
if not app_path.exists():
    raise SystemExit("Missing app/streamlit_cnn_app.py")

backup = app_path.with_suffix(".py.bak")
if not backup.exists():
    shutil.copy2(app_path, backup)

src = app_path.read_text(encoding="utf-8")
marker = "# --- UI_POLISH_START ---"
if marker in src:
    print("[OK] UI polish already applied.")
    raise SystemExit(0)

css_block = '''# --- UI_POLISH_START ---
import streamlit as st
st.markdown("""
<style>
  .block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 2.5rem; }
  [data-testid="stFileUploaderDropzone"] {
    border: 1px dashed rgba(34, 197, 94, 0.45);
    border-radius: 14px;
    background: rgba(18, 29, 26, 0.75);
  }
  [data-testid="stImage"] img, [data-testid="stVegaLiteChart"], [data-testid="stDataFrame"] {
    border-radius: 14px;
    border: 1px solid rgba(238, 247, 243, 0.08);
  }
  div[data-testid="stAlert"] { border-radius: 12px; }
  .asl-hero {
    padding: 1.1rem 1.4rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(34,197,94,0.16), rgba(16,185,129,0.05));
    border: 1px solid rgba(34, 197, 94, 0.28);
    margin-bottom: 1.1rem;
  }
  .asl-hero h1 { font-size: 1.65rem; margin: 0 0 0.25rem 0; letter-spacing: -0.02em; }
  .asl-hero p { margin: 0; color: #9fb5ab; font-size: 0.95rem; }
</style>
<div class="asl-hero">
  <h1>ASL Landmark Recognition</h1>
  <p>MediaPipe 21-point landmarks + 78-feature PyTorch MLP</p>
</div>
""", unsafe_allow_html=True)
# --- UI_POLISH_END ---
'''

if "st.set_page_config" in src:
    lines = src.splitlines(keepends=True)
    out, inserted = [], False
    for line in lines:
        out.append(line)
        if not inserted and ")" in line and "layout" in "".join(out[-4:]):
            out.append("\n" + css_block + "\n")
            inserted = True
    src = "".join(out) if inserted else css_block + "\n" + src
else:
    src = css_block + "\n" + src

app_path.write_text(src, encoding="utf-8")
print(f"[OK] Polished {app_path} (backup at {backup})")
