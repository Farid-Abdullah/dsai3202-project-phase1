# source this file in every new SSH window:   source phase2/scripts/00_env.sh
# Plays the role of the labs' bootstrap.sh + .env: names, az defaults, VM Python packages. Creates nothing in Azure.
[ -f ~/.config/dsai3202/lab3.env ] && source ~/.config/dsai3202/lab3.env      # RG, SA from Lab 3
export STUDENT_ID=${STUDENT_ID:-60304642}
export SA=${SA:-amazonlake$STUDENT_ID}       # the lake (Lab 3)
export WS=${WS:-mlwdsai3202$STUDENT_ID}      # Azure ML workspace (Lab 8)
export EP=${EP:-epcart$STUDENT_ID}           # Phase-2 endpoint (Lab-10 used epdsai3202<id>)
export MODEL=cart-conversion
export P2="$(git rev-parse --show-toplevel 2>/dev/null)/phase2"
[ -d "$P2/project" ] || { echo "run this from inside the repo folder"; return 1; }
[ -n "$RG" ] || { echo "RG is empty: export RG=<your resource group> and source again"; return 1; }
az account show -o none 2>/dev/null || az login --use-device-code
az configure --defaults group=$RG workspace=$WS location=qatarcentral
# Same VM packages as the Lab-8/9/10 bootstraps, plus xgboost-cpu (to load the model on this VM, Lab-10 style)
if ! python3 -c "import mlflow, sklearn, xgboost, pandas, pyarrow, adlfs, azure.identity, azureml.mlflow; assert sklearn.__version__=='1.5.2'" 2>/dev/null; then
  echo "installing VM packages (once, a few minutes) ..."
  PKGS=("mlflow-skinny>=2.17,<3" "azureml-mlflow==1.58.0" "scikit-learn==1.5.2" "numpy==1.26.4" "scipy==1.13.1"
        "pandas==2.2.3" "pyarrow==17.0.0" "adlfs==2024.7.0" azure-identity "xgboost-cpu==2.1.1")
  python3 -m pip install --user --quiet "${PKGS[@]}" 2>/dev/null || python3 -m pip install --user --quiet --break-system-packages "${PKGS[@]}"
fi
echo "RG=$RG  WS=$WS  SA=$SA  EP=$EP"
