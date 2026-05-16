import pandas as pd
import numpy as np
from pathlib import Path

class TEPReactorPipeline:
    def __init__(self, file_path: str | Path):
        self.path_file = Path(file_path)
        self.df: pd.DataFrame | None = None
        self.tag_mapping: dict[str,str] = {
            'xmeas_01': 'Feed_A_kscmh',  #kilo standard cubic meters per hour
            'xmeas_02': 'Feed_D_kscmh',
            'xmeas_03': 'Feed_E_kscmh',
            'xmeas_04': 'Feed_AC_kscmh',
            'xmeas_06': 'Reactor_Feed_Rate_kscmh',
            'xmeas_07': 'Reactor_Pressure_kPag', #Kilo pascales manométricos.
            'xmeas_08': 'Reactor_Level_pct', # porcentaje de nivel en el reactor. Nivel nominal 75%.
            'xmeas_09': 'Reactor_Temp_C',
            'xmeas_17': 'Product_Flow',
            'xmeas_21': 'Cooling_Water_Temp_C',
            'xmeas_35': 'Product_G_Conc_molpct' #la cantidad de moles del componente G por cada 100 moles totales de la corriente líquida final de salida del reactor.
        }
    
    def load_and_filter(self) -> None:
        if not self.path_file.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {self.file_path}") #Valida si el archivo realmente existe en el disco duro antes de intentar abrirlo. Si no está, frena la ejecución lanzando un error (raise)

        try:
            cols_to_use = list(self.tag_mapping.keys())
            self.df = pd.read_csv(self.file_path, usecols=cols_to_use)
            self.df.rename(columns=self.tag_mapping, inplace=True) #rename aplica los nombres de los values del diccionario creado en self.tag_mapping. inplace=True modifica los datos sin copiarlos, ahorando Ram.
            self.df.dropna(inplace=True) # Elimina los datos con Nan (Not a number), lo cual previene errores matemáticos en el modelo random forest de machine learning. Inplace es para ahorra RAM, modifica los datos sin copiarlos.
        except Exception as e:
            raise RuntimeError(f"Fallo en lectura de CSV: {e}")

    def engineer_physics_features(self) -> None:
        if self.df is None:
            raise RuntimeError("El DataFrame está vacío. Cargá los datos primero.")

        # 1. Temperatura absoluta y término de van 't Hoff Isobárico, aproximación.(1/T)
        temp_k = self.df['Reactor_Temp_C'] + 273.15
        self.df['Inverse_Temp_K'] = 1 / temp_k

        # 2. Corrección de densidad de gas ideal (P/T)
        self.df['Press_Temp_Ratio'] = (self.df['Reactor_Pressure_kPag'] +101.325)/ temp_k # Pasamos a absoluta

        # 3. Proxy de conversión cruda (X)
        raw_conversion = self.df['Press_Temp_Ratio'] * self.df['Reactor_Level_pct']
        
        # Normalización estricta al rango [0, 1]
        x_min = raw_conversion.min()
        x_max = raw_conversion.max()
        self.df['Conversion_X'] = (raw_conversion - x_min) / (x_max - x_min)
        
        # Blindaje contra asíntotas del logaritmo
        self.df['Conversion_X'] = self.df['Conversion_X'].clip(lower=0.001, upper=0.999)

        # 4. Transformación Logit
        self.df['Logit_Conversion'] = np.log(self.df['Conversion_X'] / (1 - self.df['Conversion_X']))

        # 5. Logaritmo del tiempo de residencia (ln(tau))
        # Nota: Ajustar 'Product_Flow' al tag real del CSV (ej. xmeas_17)
        tau = self.df['Reactor_Level_pct'] / (self.df['Product_Flow'] + 1e-6)
        self.df['Log_Tau'] = np.log(tau + 1e-6)

    def get_processed_data(self) -> pd.DataFrame:
        self.load_and_filter()
        self.engineer_physics_features()
        return self.df
