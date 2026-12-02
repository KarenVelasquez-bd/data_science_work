import calendar
from pathlib import Path
import polars as pl


class contingencias:

    def __init__(self):
        self.server = "10.100.88.2"
        self.port = 3306
        self.database = "seguimientopedidos"
        self.username = "root"
        self.password = "7iCMKyRgksM39f3ofbehgk"
        self.driver = "{SQL Server}"
        self.tabla = "contingencias"
        self.uri = f"mysql://{self.username}:{self.password}@{self.server}:{self.port}/{self.database}"
        self.año = 2026

        self.ruta_carpeta = r"C:\Users\kadaveri\Desktop\DataScience\Python\Evaluacion_Contingencias"
        self.meses = {
            1: "enero",
            2: "febrero",
            3: "marzo",
            4: "abril",
            5: "mayo",
            6: "junio",
            7: "julio",
            8: "agosto",
            9: "septiembre",
            10: "octubre",
            11: "noviembre",
            12: "diciembre",
        }
        self.exito = True

    def seleccion_archivo_name(self):
        ruta_carpeta = self.ruta_carpeta
        ruta_archivos = Path(ruta_carpeta) / "Archivos_dash"

        # Verificar si la ruta existe
        if not ruta_archivos.exists():
            print(f"La ruta '{ruta_archivos}' no existe.")
            self.exito = False
            return

        archivos = [f for f in ruta_archivos.glob("*") if f.is_file()]

        if not archivos:
            print(
                "La carpeta está vacía o no contiene archivos. No se puede"
                " automatizar la consulta."
            )
            self.exito = False
            return

        archivo_mas_reciente = max(archivos, key=lambda f: f.stat().st_mtime)
        print(f"El archivo más reciente es: {archivo_mas_reciente.name}")

        archivo_reciente = pl.read_parquet(archivo_mas_reciente)

        self.mes_nombre = self.meses[
            archivo_reciente.select(pl.col("horagestion"))
            .max()[0, 0]
            .month
        ]
        print(f"Mes del archivo más reciente: {self.mes_nombre}")

        self.ultimo_id = archivo_reciente.select(pl.col("id")).max()[0, 0]
        print(f"Último ID del archivo más reciente: {self.ultimo_id}")

        meses_inverso = {valor: clave for clave, valor in self.meses.items()}
        self.mes_actual = meses_inverso.get(self.mes_nombre, None)

        if self.mes_actual is None:
            print(
                "No se pudo determinar el número para el mes:"
                f" {self.mes_nombre}"
            )
            self.exito = False
            return

        self.mes_consulta = self.mes_actual + 1 if self.mes_actual < 12 else 1
        print(
            f"Mes numérico actual: {self.mes_actual} | Mes para nueva"
            f" consulta: {self.mes_consulta}"
        )

        _, ultimo_dia = calendar.monthrange(self.año, self.mes_consulta)

        self.fecha_inicial = f"{self.año}-{self.mes_consulta:02d}-01"
        self.fecha_final = (
            f"{self.año}-{self.mes_consulta:02d}-{ultimo_dia:02d}"
        )

        print(f"Fecha Inicial: {self.fecha_inicial}")
        print(f"Fecha Final: {self.fecha_final}")

        self.exito = True
        return self.fecha_inicial, self.fecha_final, self.ultimo_id, self.mes_consulta

    def consulta(self, fecha_inicial = None, fecha_final = None, ultimo_id = None):
        print(f"Consultando tabla: {self.tabla}")
        fecha_inicial = fecha_inicial or self.seleccion_archivo_name()[0]
        fecha_final = fecha_final or self.seleccion_archivo_name()[1]
        ultimo_id = ultimo_id if ultimo_id is not None else self.seleccion_archivo_name()[2]

        print(f"Desde: {fecha_inicial} Hasta: {fecha_final}")
        print(f"ID Soporte mayor a: {ultimo_id}")

        query = f"""
        SELECT *
        FROM {self.tabla}
        WHERE horagestion BETWEEN '{fecha_inicial}' AND '{fecha_final}' AND id > {ultimo_id}
        """

        df_contingencias = None
        try:
            df_contingencias = pl.read_database_uri(
                query=query, uri=self.uri, engine="connectorx"
            )
            print(f"Registros cargados: {len(df_contingencias)}")
        except Exception as e:
            print(f"Error con URI : {e}")

        return df_contingencias

    def organizacion_df(self, df, mes = None):
        if mes:
            mes_consulta = mes
        else:
            mes_consulta = self.mes_consulta

        df = df.select(
            [col for col in df.columns if df[col].null_count() != df.height]
        )
        df = df.select([col for col in df.columns if df[col].n_unique() > 1])

        df = df.unique()
        df = df.sort("horagestion")
        cols_fechas = ["horagestion", "fechaClickMarca", "horacontingencia"]

        for col in cols_fechas:
            if col in df.columns and df.schema[col] == pl.String:
                df = df.with_columns(
                    pl.col(col).str.to_datetime(strict=False),
                    pl.col(col)
                    .str.to_datetime(strict=False)
                    .dt.date()
                    .alias("fecha_fechaClickMarca"),
                )

        df = df.with_columns([
            (
                (pl.col("fechaClickMarca") - pl.col("horagestion")).dt.total_seconds()
                / 60
            ).alias("Tiempo_atencion"),
            (
                (pl.col("horacontingencia") - pl.col("fechaClickMarca")).dt.total_seconds()
                / 60
            ).alias("Tiempo_respuesta"),
            pl.col("logincontingencia").str.to_lowercase(),
            (pl.col("horagestion").dt.truncate("1w") + pl.duration(days=3)).alias(
                "Semana"
            ),
        ])

        df = df.with_columns([
            (
                pl.col("Tiempo_atencion") + pl.col("Tiempo_respuesta")
            ).alias("Tiempo_total_interaccion"),
            pl.col("Semana").dt.month().alias("mes_num"),
            pl.col("Semana").dt.day().alias("dia_mes"),
        ])

        df = df.with_columns([
            ((pl.col("dia_mes") - 1) // 7 + 1).alias("semana_mes"),
            pl.col("mes_num")
            .replace_strict(self.meses, default=None)
            .alias("mes_nombre"),
        ])

        df = df.with_columns([
            (
                "Sem"
                + pl.col("semana_mes").cast(pl.Utf8)
                + " "
                + pl.col("mes_nombre")
            ).alias("Semana_str")
        ])

        df = df.with_columns(
            pl.col("macEntra")
            .n_unique()
            .over(["tarea", "observacion"])
            .alias("Cantidad_equipos")
        ).unique(subset=["tarea", "observacion"], keep="first")

        df = df.rename({"uneSourceSystem": "crm"})
        #df.write_parquet(Path(self.ruta_carpeta) / "Archivos_dash" / f"contingencias_{mes_consulta}.parquet")

        return df
