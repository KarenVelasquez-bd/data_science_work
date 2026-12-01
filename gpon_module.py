import os
import re
from pathlib import Path
import calendar
import collections
from collections import Counter
import pandas as pd
import numpy as np
import polars as pl
import joblib
import matplotlib.pyplot as plt

# NLP & Topic Modeling
import nltk
from nltk.corpus import stopwords
import spacy
import unidecode
from spellchecker import SpellChecker
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel
from wordcloud import WordCloud

# Machine Learning
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from dotenv import load_dotenv
load_dotenv(r"C:\Users\kadaveri\Desktop\DataScience\Python\Evaluacion_Soporte_GPON\Codigo\env", override=True)
class GPON:

    def __init__(self):
        self.server =  os.getenv('server')
        self.port = os.getenv('port')
        self.database = os.getenv('database')
        self.username = os.getenv('username')
        self.password = os.getenv('password')
        self.driver = '{SQL Server}'
        self.tabla = 'soporte_gpon'

        self.ruta_carpeta = Path(r"C:\Users\kadaveri\Desktop\DataScience\Python\Evaluacion_Soporte_GPON")
        self.meses = {
            1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo", 6: "junio",
            7: "julio", 8: "agosto", 9: "septiembre", 10: "octubre", 11: "noviembre", 12: "diciembre"
        }
        
        self.uri = f"mysql://{self.username}:{self.password}@{self.server}:{self.port}/{self.database}"
        
        # Vocabularios de control
        self.terminos_tecnicos = {
            "gpon", "nap", "olt", "ont", "arpon", "hilo", "vlan", "coship", "deco",
            "vlans", "nce", "ams", "script", "slot", "salesforce", "crm", "android",
            "siebel","dongle","internet", "wifi", "infra","fenix","aprovisionamiento",
            "user","premium","portafolio","actualizado","oracle","pon","mac","smnet",
            "cnx","link","https","appterreno","cbapon","splitter","sky","lan", "mega","cliente",
            "pedido","registrar","instalar","cambio","ingresar","activar","paquete","contingencia",
            "error","validar","servicio","puerto","usuario","logico","infraestructura","navegacion",
            "actualizar","correctamente","estabilizar","registro","aprovisionar","corregir","quedar",
            "sibel","garantizar"
        }
        
        self.quitar = {
            "favor", "gracias", "buenos", "buenas", "colabora","realiza","observacion",
            "tardes", "buen", "porfavor", "dias", "dia","llamada", "llamado", "compa",
            "companero","hola","ok","porfa", "feliz","tarde","buena",
            "realizo", "observaciones","asesor","identificado"
        }
        
        self.cambios_temas = {
            0: ["Configuración wifi"],
            1: ["Información cliente"]
        }

    def display_info(self):
        print(f"Server: {self.server}")
        print(f"Port: {self.port}")
        print(f"Database: {self.database}")

    def seleccion_archivo_name(self):
        ruta_archivos = self.ruta_carpeta / "Archivos_dash"
        archivos = [f for f in ruta_archivos.glob("*") if f.is_file()]

        if not archivos:
            print("La carpeta está vacía o no contiene archivos. No se puede automatizar la consulta.")
            return None
    
        archivo_mas_reciente = max(archivos, key=lambda f: f.stat().st_mtime)
        print(f"El archivo más reciente es: {archivo_mas_reciente.name}")
        
        archivo_reciente = pl.read_parquet(archivo_mas_reciente)
        mes = archivo_reciente.select(pl.col("mes_nombre")).unique()[0, 0]
        print(f"Mes del archivo más reciente: {mes}")
        
        self.ultimo_id = archivo_reciente.select(pl.col("id_soporte")).max()[0, 0]
        print(f"Último ID del archivo más reciente: {self.ultimo_id}")

        meses_inverso = {valor: clave for clave, valor in self.meses.items()}
        
        self.mes_actual = meses_inverso.get(mes, None)
        
        if self.mes_actual is None:
            print(f"No se pudo determinar el número para el mes: {mes}")
            return None

        self.mes_consulta = self.mes_actual + 1 if self.mes_actual < 12 else 1
        print(f"Mes numérico actual: {self.mes_actual} | Mes para nueva consulta: {self.mes_consulta}")
        
        año = 2026
        _, ultimo_dia = calendar.monthrange(año, self.mes_consulta)

        self.fecha_inicial = f"{año}-{self.mes_consulta:02d}-01"
        self.fecha_final = f"{año}-{self.mes_consulta:02d}-{ultimo_dia:02d}"

        print(f"Fecha Inicial: {self.fecha_inicial}")  
        print(f"Fecha Final: {self.fecha_final}")

        return self.fecha_inicial, self.fecha_final, self.ultimo_id, self.mes_consulta,  

    def consulta(self, fecha_inicial = None, fecha_final = None, ultimo_id = None):

        print(f"Consultando tabla: {self.tabla}")
        fecha_inicial = fecha_inicial or self.seleccion_archivo_name()[0]
        fecha_final = fecha_final or self.seleccion_archivo_name()[1]
        ultimo_id = ultimo_id if ultimo_id is not None else self.seleccion_archivo_name()[2]
        
        print(f"Desde: {fecha_inicial} Hasta: {fecha_final}")
        print(f"ID Soporte mayor a: {ultimo_id}")
        print(f"Consultando tabla: {self.tabla}")
       

        query = f"""
        SELECT *
        FROM {self.tabla}
        WHERE fecha_solicitud_firebase BETWEEN '{fecha_inicial}' AND '{fecha_final}' AND id_soporte > {ultimo_id}
        """

        df_GPON = None
        try:
            df_GPON = pl.read_database_uri(query=query, uri=self.uri, engine="connectorx")
            print(f"Registros cargados: {len(df_GPON)}")
        except Exception as e:
            print(f"Error con URI : {e}")
        return df_GPON

    def organizacion_df(self, df, proveedor=None):
        if proveedor:
            df = df.filter(pl.col("proveedor").is_in(proveedor))

        cantidad_proveedores = df.select(pl.col("proveedor")).n_unique()
        if cantidad_proveedores > 1:
            prov = f"{proveedor}"
        else:
            prov = f"{df.select(pl.col('proveedor')).unique()[0, 0]}"

        
        categoria = {"Instalación": "Aprovisionamiento", "Reparacion": "Aseguramiento"}

        df = df.select([col for col in df.columns if df[col].null_count() != df.height])
        df = df.unique().sort("fecha_solicitud_firebase")

        df = df.with_columns([
            pl.col("fecha_solicitud_firebase").cast(pl.Datetime),
            pl.col("fecha_marca").cast(pl.Datetime),
            pl.col("fecha_respuesta").cast(pl.Datetime),
            pl.col("login").str.to_lowercase(),
            pl.col("tasktypecategory").replace(categoria),
            (pl.col("fecha_solicitud_firebase").dt.truncate("1w") + pl.duration(days=3)).alias("Semana"),
            pl.col("respuesta_tipificaciones").str.replace_all(r"(?i)slot trocado", "Puerto trocado").str.split(", "),
            pl.col("respuesta_soporte").str.split(", "),
            ((pl.col("fecha_marca") - pl.col("fecha_solicitud_firebase")).dt.total_seconds() / 60).round().cast(pl.Int64).alias("Minutos_toma"),
            ((pl.col("fecha_respuesta") - pl.col("fecha_marca")).dt.total_seconds() / 60).round().cast(pl.Int64).alias("Minutos_respuesta"),

        ])

        df = df.with_columns([
            pl.col("Semana").dt.month().alias("mes_num"),
            pl.col("Semana").dt.day().alias("dia_mes"),
        ])

        df = df.with_columns([
            ((pl.col("dia_mes") - 1) // 7 + 1).alias("semana_mes")
        ])

        df = df.with_columns([
            pl.col("mes_num").map_elements(lambda x: self.meses.get(x, None), return_dtype=pl.Utf8).alias("mes_nombre")
        ])

        df = df.with_columns([
            ("Sem" + pl.col("semana_mes").cast(pl.Utf8) + " " + pl.col("mes_nombre")).alias("Semana_str"),
            pl.col("respuesta_tipificaciones").list.len().alias("n_tip")
        ])
        return df, prov


    def limpieza_observacion(self, df):
        nltk.download("stopwords", quiet=True)
        nlp = spacy.load("es_core_news_sm")
        palabras_comunes = set(stopwords.words("spanish"))
        spell = SpellChecker(language='es')
        spell.word_frequency.load_words(self.terminos_tecnicos)
        spell.word_frequency.load_words(self.quitar)

        def reemplazar_errores(df_in, prueba=None):
            reemplazos = {
                "dongol": "dongle", "vlar": "vlan", r"\baprov\b": "aprovisionar",
                r"\binfra\b": "infraestructura", r"\binfo\b": "informacion",
                r"\bactu\b": "actualizar", "enviir": "enviar"
            }
            if prueba is None:
                col = pl.col("observacion").str.to_lowercase()
                for malo, bueno in reemplazos.items():
                    col = col.str.replace_all(malo, bueno)
                return df_in.with_columns(col)
            else:
                texto = prueba
                for malo, bueno in reemplazos.items():
                    texto = re.sub(malo, bueno, texto)
                return texto

        def normalizar(t):
            t = unidecode.unidecode(t)
            t = re.sub(r'\b[a-z]+_[a-z]+\b', '', t)
            t = re.sub(r'\b[a-z]+__[a-z]+\b', '', t)
            t = re.sub(r'[^\w\s]+', ' ', t)
            t = re.sub(r'\b\w*\d\w*\b', '', t)
            t = re.sub(r'\b\w{1}\b', '', t)
            return re.sub(r'\s+', ' ', t).strip()

        def limpiar_corpus(textos_in):
            textos_in = [t.lower() for t in textos_in]
            textos_in = [normalizar(t) for t in textos_in]
            palabras_a_quitar = palabras_comunes | self.quitar
            textos_in = [" ".join([p for p in t.split() if p not in palabras_a_quitar]) for t in textos_in]
            return [" ".join([token.lemma_ for token in doc if not token.is_space]) for doc in nlp.pipe(textos_in, batch_size=64)]

        df = reemplazar_errores(df)
        textos = df.select(pl.col("observacion")).to_series().to_list()
        textos_limpios = limpiar_corpus(textos)
        
        return df.with_columns(pl.Series("observacion_limpia", textos_limpios))


    def filtrar_etiquetas(self, lista, fase_final=False, entrenamiento=False):
        etiquetas_ok = {'Actualizar Infra', 'Aprovisionar', 'Estabilizar Pon', 'IP navegación', 'Configurar VLAN', 'Cam_Eq', 'Contingencia', 'Reenvió Registros', 'Puertos Lan'}
        etiquetas_precaucion = {'Puerto trocado', 'Solicitud innecesaria', 'Validación de parámetros'}
        etiquetas_temas = {"Validación", "Consulta portafolio", "Gestión TR y diágnostico", "Configuración wifi", "Vinculación", "Gestión incidencias"}

        if not fase_final:
            etiquetas = etiquetas_ok | etiquetas_precaucion if entrenamiento else etiquetas_ok | etiquetas_precaucion | {"Validación general"}
        else:
            etiquetas = etiquetas_ok | etiquetas_precaucion | etiquetas_temas if entrenamiento else etiquetas_ok | etiquetas_precaucion | etiquetas_temas | {"Validación general"}
        return [e for e in lista if e in etiquetas]

    def preparacion_datos(self, df, tareas_outliers=None, fase_final=False, entrenamiento=False):
        df = df.with_columns(
            pl.col('respuesta_tipificaciones').map_elements(
                lambda x: self.filtrar_etiquetas(x, fase_final, entrenamiento),
                return_dtype=pl.List(pl.Utf8)
            ).alias('tipificaciones_filtradas')
        )
        tipi_cero = df.filter(pl.col('tipificaciones_filtradas').list.len() == 0)
        print(f"Porcentaje de observaciones sin tipificaciones: {(tipi_cero.shape[0] / df.shape[0]) * 100}%")

        df = df.filter(pl.col('tipificaciones_filtradas').list.len() > 0)
        conteo_entrenamiento = Counter(tip for lista in df['tipificaciones_filtradas'] for tip in lista)
        print(conteo_entrenamiento)

        if tareas_outliers:
            df = df.filter(pl.col("tarea").is_in(tareas_outliers))
            
        return self.limpieza_observacion(df)


    def model_one_vs_all(self, data, tareas_outliers=None, nuevo=False, fase_final=False, entrenamiento=False):
        if fase_final:
            df = data
            col = 'respuesta_tipificaciones_tema'
            nombre = "con_tema_final"
        else:
            df = self.preparacion_datos(data, tareas_outliers, fase_final, entrenamiento)
            col = 'tipificaciones_filtradas'
            nombre = "sin_tema_final"

        if nuevo:
            encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
            df = df.filter(pl.col('observacion_limpia').is_not_null())
            X = encoder.encode(df['observacion_limpia'].to_list(), show_progress_bar=True)
            np.save(f"{self.ruta_carpeta}/Archivos_modelo/embeddings_{nombre}.npy", X)
        else:
            X = np.load(f"{self.ruta_carpeta}/Archivos_modelo/embeddings_{nombre}.npy")

        if nuevo:
            mlb = MultiLabelBinarizer()
            y = mlb.fit_transform(df[col].to_list())
            joblib.dump(mlb, f"{self.ruta_carpeta}/Archivos_modelo/mlb_{nombre}.joblib")
        else:
            mlb = joblib.load(f"{self.ruta_carpeta}/Archivos_modelo/mlb_{nombre}.joblib")
            y = mlb.transform(df[col].to_list())

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if nuevo:
            clf = OneVsRestClassifier(LogisticRegression(max_iter=1000))
            clf.fit(X_train, y_train)
            joblib.dump(clf, f"{self.ruta_carpeta}/Archivos_modelo/modelo_{nombre}.joblib")
        else:
            clf = joblib.load(f"{self.ruta_carpeta}/Archivos_modelo/modelo_{nombre}.joblib")

        y_pred = clf.predict(X_test)
        report = classification_report(y_test, y_pred, target_names=mlb.classes_, output_dict=True)
        return pd.DataFrame(report).T.sort_values('f1-score')


    def tabla_metricas(self, df, fase_final=False):  
        def colorear_metricas(val):
            try:
                val = float(val)
                if val < 0.5: return 'background-color: #ffb3b3; color: black;'
                elif 0.5 <= val < 0.6: return 'background-color: #ffd27f; color: black;'
                else: return 'background-color: #b7f0b1; color: black;'
            except: return ''

        cols_metricas = ['precision', 'recall', 'f1-score']
        filas_finales = ['micro avg', 'macro avg', 'weighted avg', 'samples avg']
        filas_normales = [idx for idx in df.index if idx not in filas_finales]
        df = df.loc[filas_normales + [f for f in filas_finales if f in df.index]]
        
        styled_report = (df.style.map(colorear_metricas, subset=cols_metricas)
                         .format({'precision': '{:.2f}', 'recall': '{:.2f}', 'f1-score': '{:.2f}', 'support': '{:.0f}'})
                         .set_table_styles([
                             {'selector': 'th', 'props': [('background-color', "#f9fcff"), ('color', 'black'), ('font-weight', 'bold'), ('text-align', 'center')]},
                             {'selector': 'td', 'props': [('text-align', 'center'), ('padding', '6px')]},
                             {'selector': 'table', 'props': [('border-collapse', 'collapse'), ('width', '100%'), ('font-family', 'Arial')]}
                         ]))
        return styled_report


    def predict(self, data,mes = None, tareas_outliers=None, fase_final=False, entrenamiento=False):
        if mes:
            mes_consulta = mes
        else:
            mes_consulta = self.mes_consulta

        if fase_final:
            df = data
            col = 'respuesta_tipificaciones_tema'
            nombre = "con_tema_final"
        else:
            df = self.preparacion_datos(data, tareas_outliers, fase_final, entrenamiento)
            print("Procesando datos para predicción...")
            col = 'tipificaciones_filtradas'
            nombre = "sin_tema_final"

        clf = joblib.load(f"{self.ruta_carpeta}/Archivos_modelo/modelo_{nombre}.joblib")
        mlb = joblib.load(f"{self.ruta_carpeta}/Archivos_modelo/mlb_{nombre}.joblib")
        encoder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        X = encoder.encode(df['observacion_limpia'].to_list(), show_progress_bar=True)

        umbral = 0.45
        y_prob_array = clf.predict_proba(X)
        y_pred = (y_prob_array >= umbral).astype(int)
        y_prob = y_prob_array.tolist()
        predicciones = mlb.inverse_transform(y_pred)

        conteo = collections.Counter([item for sublist in predicciones for item in sublist])
        print(f"Suma de predicciones: {y_pred.sum()}\nDistribución de etiquetas predichas:\n{conteo}")

        if not fase_final:
            df_preds = pl.DataFrame({"id_soporte": df["id_soporte"], "observacion_limpia": df["observacion_limpia"], "respuesta_tipificaciones_modelada": predicciones, "probabilidad_tipificacion_modelada": y_prob})
        else:
            df_preds = pl.DataFrame({"id_soporte": df["id_soporte"], "respuesta_tipificaciones_modelada_final": predicciones, "probabilidad_tipificacion_modelada_final": y_prob})
        
        data = df.join(df_preds, on="id_soporte", how="left")
        if not fase_final:
            data = data.with_columns(pl.when((pl.col('respuesta_tipificaciones_modelada').is_null()) | (pl.col('respuesta_tipificaciones_modelada').list.len() == 0)).then(pl.lit(["sin tipificacion modelada"])).otherwise(pl.col('respuesta_tipificaciones_modelada')).alias('respuesta_tipificaciones_modelada'))
            #data = data.write_parquet(f"{self.ruta_carpeta}/Archivos_dash/GPON_{mes_consulta}.parquet")        
        return data


    def pretratamiento_lda(self, df, r_inicio, r_final, fase_final=False):
        df = df.filter(pl.col('respuesta_tipificaciones_modelada') == ["sin tipificacion modelada"]) if not fase_final else df.filter(pl.col('respuesta_tipificaciones_tema') == ["Inconcluso"])
        docs = [str(texto).split() for texto in df['observacion_limpia']]

        diccionario = Dictionary(docs)
        diccionario.filter_extremes(no_below=2, no_above=0.8)
        corpus = [diccionario.doc2bow(doc) for doc in docs]
        coherence_scores = []

        for n in range(r_inicio, r_final):
            model = LdaModel(corpus, num_topics=n, id2word=diccionario, passes=15, random_state=42, alpha='auto')
            cm = CoherenceModel(model=model, texts=docs, dictionary=diccionario, coherence='c_v')
            coherence_scores.append((n, cm.get_coherence(), model))
            print(f"Temas: {n} | Coherencia: {cm.get_coherence():.4f}")

        ns, scores, models = zip(*coherence_scores)
        plt.figure(figsize=(8, 4))
        plt.plot(ns, scores, marker='o', color='steelblue')
        plt.xlabel('Número de temas')
        plt.ylabel('Coherencia (c_v)')
        plt.tight_layout()
        plt.savefig('coherencia_lda.png', dpi=150)
        plt.close()

        mejor_n, mejor_score, lda_final = max(coherence_scores, key=lambda x: x[1])
        print(f"\nMejor modelo: {mejor_n} temas (coherencia: {mejor_score:.4f})")
        return df, diccionario, corpus


    def model_lda(self, df, diccionario, corpus, n, fase_final=False):
        os.makedirs("topicos", exist_ok=True)
        lda = LdaModel(corpus=corpus, id2word=diccionario, num_topics=n, random_state=42, passes=10, alpha='auto')
        
        def tema_dominante(bow, modelo_lda):
            temas = modelo_lda.get_document_topics(bow)
            return max(temas, key=lambda x: x[1]) if temas else (None, 0)

        for i in range(0, n):
            plt.figure()
            plt.imshow(WordCloud(background_color='white', prefer_horizontal=1.0).fit_words(dict(lda.show_topic(i, 20))))
            plt.axis("off")
            plt.title(f"Tópico {i}")
            plt.savefig(f"topicos/topico_{i}.png", dpi=150, bbox_inches='tight')
            plt.close()

        if not fase_final:
            df = df.with_columns([
                pl.Series("tema_lda", [tema_dominante(bow, lda)[0] for bow in corpus]),
                pl.Series("prob_tema", [tema_dominante(bow, lda)[1] for bow in corpus])
            ])
            df = df.with_columns(pl.col('tema_lda').map_elements(lambda x: self.cambios_temas.get(x, None), return_dtype=pl.List(pl.Utf8)).alias("tema_modelado"))
            print("\nDistribución de documentos por tema:")
            print(df["tema_modelado"].value_counts().sort("count", descending=True))
        return df
    
    def union_modelada_lda(self, df1, df2):  
        df2 = df2.select("id_soporte", "tema_modelado", "prob_tema")
        df = df1.join(df2, on="id_soporte", how="left").unique(subset="id_soporte", keep="last")
        
        return df.with_columns(pl.when(pl.col('respuesta_tipificaciones_modelada') == ["sin tipificacion modelada"]).then(pl.col('tema_modelado')).otherwise(pl.col('respuesta_tipificaciones_modelada')).alias('respuesta_tipificaciones_tema'))