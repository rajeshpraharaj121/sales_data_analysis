import json

notebook_path = 'sales_data analysis.ipynb'

with open(notebook_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Consolidate imports in the first code cell
import_cell_content = [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import warnings\n",
    "import matplotlib.ticker as mticker\n",
    "from sklearn.ensemble import RandomForestRegressor\n",
    "from sklearn.model_selection import cross_val_score, train_test_split\n",
    "from sklearn.metrics import mean_absolute_error, r2_score\n",
    "from sklearn.preprocessing import LabelEncoder, StandardScaler\n",
    "from prophet import Prophet\n",
    "from IPython.display import display, HTML\n",
    "\n",
    "# Suppress warnings\n",
    "warnings.filterwarnings(\"ignore\")\n",
    "\n",
    "# Set plotting styles\n",
    "sns.set_theme(style=\"whitegrid\", palette=\"muted\") \n",
    "plt.rcParams[\"figure.dpi\"] = 120\n",
    "plt.rcParams[\"font.size\"] = 11\n"
]

for cell in nb['cells']:
    if cell['cell_type'] == 'code' and 'import numpy as np' in "".join(cell['source']):
        cell['source'] = import_cell_content
        break

# 2. Fix FutureWarnings and redundant imports
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell['source'])
        
        # Add observed=False to groupby
        if 'df.groupby("Age_Group")' in source:
            source = source.replace('df.groupby("Age_Group")', 'df.groupby("Age_Group", observed=False)')
            cell['source'] = [line + '\n' for line in source.split('\n')]
            # Clean up the trailing newlines added by split/join logic if needed
            if cell['source'][-1] == '\n': cell['source'].pop()

        # Remove redundant import cells
        if 'import matplotlib.pyplot as plt' in source and 'import numpy as np' not in source:
            cell['source'] = ["# Redundant imports removed\n"]

# Save the modified notebook
with open(notebook_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook updated successfully.")
