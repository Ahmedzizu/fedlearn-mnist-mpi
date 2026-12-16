#!/usr/bin/env bash
# =============================================================================
#  ONE-SHOT SETUP  --  من الصفر لحد النتائج بأمر واحد
#
#  شغّل من مجلد المشروع:
#        bash setup.sh
#
#  بيعمل:
#   1) يتأكد من بايثون
#   2) يعمل بيئة افتراضية (.venv) وينصّب المكتبات
#   3) يحاول يجهّز MPI (لو متاح) -- لو مش متاح يكمّل بنسخة بدون توزيع (نفس النتيجة)
#   4) ينزّل بيانات MNIST
#   5) يشغّل المشروع كله (مركزي + FedAvg + FedProx) ويطلّع الشوارت
#
#  النتائج النهائية في مجلد  results/  والشوارت صور PNG جواه.
# =============================================================================
set -u
cd "$(dirname "$0")"
say(){ printf "\n\033[1;34m==>\033[0m %s\n" "$*"; }
ok(){  printf "\033[1;32m   ✔ %s\033[0m\n" "$*"; }
warn(){ printf "\033[1;33m   ! %s\033[0m\n" "$*"; }

# -- 1) python ----------------------------------------------------------------
say "1/5  التأكد من بايثون"
PY=python3; command -v $PY >/dev/null 2>&1 || PY=python
if ! command -v $PY >/dev/null 2>&1; then
  echo "لازم تنصّب Python 3 الأول: https://www.python.org/downloads/"; exit 1
fi
ok "$($PY --version 2>&1)"

# -- 2) venv + deps -----------------------------------------------------------
say "2/5  تجهيز البيئة وتنصيب المكتبات (ممكن تاخد دقيقة أو اتنين)"
[ -d .venv ] || $PY -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q numpy matplotlib
ok "numpy + matplotlib جاهزين"

# -- 3) MPI (اختياري) ---------------------------------------------------------
say "3/5  محاولة تجهيز MPI (للتشغيل الموزّع الحقيقي)"
RUNNER=seq
if command -v mpiexec >/dev/null 2>&1; then
  # في MPI على النظام -> ننصّب mpi4py عليه
  python -m pip install -q mpi4py 2>/dev/null && RUNNER=mpi
fi
if [ "$RUNNER" != "mpi" ]; then
  # تجربة Intel MPI من pip (بيشتغل على Linux x86_64 من غير صلاحيات)
  python -m pip install -q mpi4py impi-rt 2>/dev/null
  export LD_LIBRARY_PATH="$PWD/.venv/lib:${LD_LIBRARY_PATH:-}"
  export I_MPI_FABRICS=shm FI_PROVIDER=shm
  if mpiexec -n 2 python -c "from mpi4py import MPI" >/dev/null 2>&1; then
    RUNNER=mpi
  fi
fi
if [ "$RUNNER" = "mpi" ]; then
  ok "MPI شغّال -> هنشغّل النسخة الموزّعة الحقيقية"
else
  warn "MPI مش متاح على الجهاز ده -> هنكمّل بالنسخة التسلسلية (بتدّي نفس الأرقام بالظبط)"
fi

# -- 4) data ------------------------------------------------------------------
say "4/5  تنزيل بيانات MNIST (مرة واحدة، محتاج إنترنت)"
python scripts/download_mnist.py
ok "الداتا جاهزة"

# -- 5) run everything --------------------------------------------------------
say "5/5  تشغيل المشروع (مركزي + FedAvg + FedProx + الشوارت)"
RUNNER=$RUNNER NP=6 bash scripts/run_all.sh

echo
echo "============================================================"
ok "خلصنا! 🎉"
echo "   • الشوارت:   results/accuracy_per_round.png وغيرها"
echo "   • الأرقام:   results/summary.json"
echo "   • الشرح:     docs/index.html   (افتحه في المتصفح)"
echo "   • العرض:     docs/presentation.html"
echo "============================================================"
