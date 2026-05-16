import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from tqdm import tqdm

class TEPReactorPipeline:
    def __init__(self, train_path: str | Path, test_path: str | Path):
        self.train_path = Path(train_path)
        self.test_path = Path(test_path)
        
        self.df_train: pd.DataFrame | None = None
        self.df_test: pd.DataFrame | None = None
        
        # Guardamos los números del set de entrenamiento para aplicarlos al testeo
        self.x_min: float | None = None
        self.x_max: float | None = None
        
        self.tag_mapping: dict[str,str] = {
            'xmeas_1': 'Feed_A_kscmh', 
            'xmeas_2': 'Feed_D_kscmh',
            'xmeas_3': 'Feed_E_kscmh',
            'xmeas_4': 'Feed_AC_kscmh',
            'xmeas_6': 'Reactor_Feed_Rate_kscmh',
            'xmeas_7': 'Reactor_Pressure_kPag', # kilo pascal manométrico
            'xmeas_8': 'Reactor_Level_pct', 
            'xmeas_9': 'Reactor_Temp_C',
            'xmeas_17': 'Product_Flow', # m3/h
            'xmeas_21': 'Cooling_Water_Temp_C',
            'xmeas_35': 'Product_G_Conc_molpct', # Porcentaje molar del producto G en el flujo de salida
            'faultNumber': 'faultNumber',
            'simulationRun': 'simulationRun',
            'sample': 'sample'
        }
        
        self.model_lr = LinearRegression()
        self.model_rf = RandomForestRegressor(
            n_estimators=100, 
            max_depth=10, 
            min_samples_leaf= 10, #Freno a memorización de datos
            max_features='sqrt',   # Disminuir la correlación de árboles
            random_state=42, 
            verbose=2, 
            n_jobs=-1
        )
        
        self.features = ['Press_Temp_Ratio', 'Inverse_Temp_K', 'Log_Tau', 'Reactor_Pressure_kPag', 'Reactor_Temp_C']
        self.target = 'Product_G_Conc_molpct'  # El objetivo ahora es la pureza real

    def _load_and_filter_single(self, file_path: Path, desc: str) -> pd.DataFrame:
        """Método para leer y aislar la Falla 14 de un archivo específico. Válvula de refrigeración atascada"""
        if not file_path.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {file_path}")

        try:
            cols_to_use = list(self.tag_mapping.keys())
            iter_csv = pd.read_csv(file_path, usecols=cols_to_use, chunksize=100000)
            
            chunks = []
            for chunk in tqdm(iter_csv, desc=desc):
                # Analizamos explícitamente a la Falla 8 (ruido Gausseano)
                mask = (chunk['faultNumber'] == 8) & (chunk['simulationRun'] <= 50)
                filtered_chunk = chunk[mask]
                
                if not filtered_chunk.empty:
                    chunks.append(filtered_chunk)
                    
            if not chunks:
                raise ValueError(f"No se encontraron datos de la Falla 8, Simulación 1 en {file_path.name}.")

            df = pd.concat(chunks, ignore_index=True)
            df.rename(columns=self.tag_mapping, inplace=True)
            df.drop(columns=['faultNumber', 'simulationRun', 'sample'], inplace=True)
            df.dropna(inplace=True)
            return df
            
        except Exception as e:
            raise RuntimeError(f"Fallo en lectura de CSV ({file_path.name}): {e}")

    def _engineer_physics_single(self, df: pd.DataFrame, is_train: bool) -> pd.DataFrame:
        temp_k = df['Reactor_Temp_C'] + 273.15
        df['Inverse_Temp_K'] = 1 / temp_k

        press_abs_kpa = df['Reactor_Pressure_kPag'] + 101.325
        df['Press_Temp_Ratio'] = press_abs_kpa / temp_k

        tau = df['Reactor_Level_pct'] / (df['Product_Flow'] + 1e-6)
        df['Log_Tau'] = np.log(tau + 1e-6)
        
        lags = [1, 2, 3]
        for lag in lags:
            df[f'Press_Temp_Ratio_lag_{lag}'] = df['Press_Temp_Ratio'].shift(lag)
            df[f'Inverse_Temp_K_lag_{lag}'] = df['Inverse_Temp_K'].shift(lag)
            df[f'Log_Tau_lag_{lag}'] = df['Log_Tau'].shift(lag)
        
        lag_features = [col for col in df.columns if '_lag_' in col]
        
        if is_train:
            self.features.extend(lag_features)
            self.features = list(dict.fromkeys(self.features))

        df.dropna(subset=self.features + [self.target], inplace=True)
        return df

    def prepare_data(self) -> None:
        """Orquesta la lectura y transformación de ambos archivos."""
        self.df_train = self._load_and_filter_single(self.train_path, "Ingestando Training")
        self.df_test = self._load_and_filter_single(self.test_path, "Ingestando Testing")
        
        self.df_train = self._engineer_physics_single(self.df_train, is_train=True)
        self.df_test = self._engineer_physics_single(self.df_test, is_train=False)

    def train_and_evaluate(self) -> None:
        if self.df_train is None or self.df_test is None:
            raise RuntimeError("Los DataFrames están vacíos. Ejecutá prepare_data() primero.")
        
        # Extracción de las matrices
        X_train = self.df_train[self.features]
        y_train = self.df_train[self.target].to_numpy(dtype=float)
        
        X_test = self.df_test[self.features]
        y_test = self.df_test[self.target].to_numpy(dtype=float)
        
        # --- Regresión Lineal ---
        self.model_lr.fit(X_train, y_train)
        preds_lr = self.model_lr.predict(X_test)
        
        r2_lr = r2_score(y_test, preds_lr)
        rmse_lr = np.sqrt(mean_squared_error(y_test, preds_lr))

        # --- Random Forest ---
        self.model_rf.fit(X_train, y_train)
        preds_rf = self.model_rf.predict(X_test)
        
        r2_rf = r2_score(y_test, preds_rf)
        rmse_rf = np.sqrt(mean_squared_error(y_test, preds_rf))

        print("\n--- Predicción de Pureza de Producto G (Soft Sensor) ---")
        print(f"Regresión Lineal -> R2: {r2_lr:.4f} | RMSE: {rmse_lr:.4f} mol%")
        print(f"Random Forest    -> R2: {r2_rf:.4f} | RMSE: {rmse_rf:.4f} mol%")

    def run_pipeline(self) -> None:
        self.prepare_data()
        self.train_and_evaluate()

if __name__ == "__main__":
    # Pasa las rutas exactas de ambos archivos al constructor
    pipeline = TEPReactorPipeline("TEP_Faulty_Training.csv", "TEP_Faulty_Testing.csv")
    pipeline.run_pipeline()