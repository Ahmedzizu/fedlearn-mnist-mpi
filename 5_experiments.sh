#!/usr/bin/env bash
# =============================================================================
#  الشخص 5 — التجارب والنتائج والعرض
#  الملفات بتاعتك:  scripts/run_all.sh · scripts/run_experiments.sh ·
#                   src/plot_results.py · setup.sh · docs/* · results/*
# =============================================================================
#  عرّف git باسمك وإيميلك الأول، بعدين شغّل: bash 5_experiments.sh
# =============================================================================
set -e
REPO_URL="https://github.com/Ahmedzizu/fedlearn-mnist-mpi.git"
PROJECT_DIR="F:/study/college/رابعة/Distributed computing/fedlearn-project"

[ "$REPO_URL" = "PUT_REPO_URL_HERE" ] && { echo "✋ حط REPO_URL و PROJECT_DIR الأول"; exit 1; }
WORK="fedlearn_upload_p5"
rm -rf "$WORK"; git clone "$REPO_URL" "$WORK"; cd "$WORK"
git pull --rebase origin main 2>/dev/null || true

mkdir -p scripts src docs results
cp "$PROJECT_DIR/scripts/run_all.sh"         scripts/
cp "$PROJECT_DIR/scripts/run_experiments.sh" scripts/
cp "$PROJECT_DIR/src/plot_results.py"        src/
cp "$PROJECT_DIR/setup.sh"                   .
cp -r "$PROJECT_DIR/docs/."                  docs/
cp -r "$PROJECT_DIR/results/."               results/

git add scripts/run_all.sh scripts/run_experiments.sh src/plot_results.py setup.sh docs results
git commit -m "feat(experiments): runners, plots, results and project docs/presentation"
git pull --rebase origin main 2>/dev/null || true
git push origin main
echo "✔ تمام، جزء التجارب والنتائج والعرض اترفع باسمك. المشروع كامل دلوقتي 🎉"
