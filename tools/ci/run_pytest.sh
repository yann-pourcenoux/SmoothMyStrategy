set -euxo pipefail

source tools/ci/before_script.sh

GIT_PYTHON_GIT_EXECUTABLE=`pwd`
echo $GIT_PYTHON_GIT_EXECUTABLE

mkdir -p data

python src/data/download.py --tickers SXR8.DE EUNK.DE IS3N.DE
pytest -n auto src
