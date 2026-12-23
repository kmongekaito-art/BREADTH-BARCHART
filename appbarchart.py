import os
import sys
import asyncio
import subprocess
import threading
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import yfinance as yf
from io import StringIO
from playwright.async_api import async_playwright
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Configuración de la página
st.set_page_config(page_title="Market Breadth Analyzer (Barchart)", layout="wide")

# ==========================================
# MAPEO DE TICKERS A SÍMBOLOS DE BARCHART
# ==========================================
BARCHART_SYMBOLS = {
    'SPY': ["$AVVT", "$DVCT", "$HIGN", "$LOWN"],
    'QQQ': ["$AVVQ", "$DVCQ", "$HIGQ", "$LOWQ"]
}

# ==========================================
# PASO 1: INSTALACIÓN DE CHROMIUM
# ==========================================
@st.cache_resource(show_spinner="🔧 Preparando Chromium (solo la primera vez, ~1 min)...")
def ensure_chromium_installed():
    """Instala Chromium sin capturar la salida, evitando que parezca congelado."""
    try:
        print("⏳ Iniciando verificación/descarga de Chromium... (revisa los logs si tarda)")
        proc = subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            text=True, timeout=180
        )
        print(f"✅ Proceso de Chromium finalizado. Código: {proc.returncode}")
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        st.error("⏱️ La instalación de Chromium tardó demasiado. Intenta recargar.")
        return False
    except Exception as exc:
        st.error(f"⚠️ Error instalando Chromium: {exc}")
        return False

# ==========================================
# PASO 2: LÓGICA DE SCRAPING
# ==========================================
def _parsear_respuesta(raw_text):
    """Convierte la respuesta CSV de Barchart en una Serie de cierres indexada por fecha."""
    text = raw_text.strip()
    if not text:
        return None
    header = "Symbol,Date,Open,High,Low,Close,Volume"
    csv_completo = header + "\n" + text
    df = pd.read_csv(StringIO(csv_completo))
    df.columns = [str(c).strip().strip('"') for c in df.columns]
    cols = {c.lower(): c for c in df.columns}
    date_col = cols.get("date") or cols.get("timestamp")
    close_col = cols.get("close") or cols.get("last")
    if not date_col or not close_col:
        raise ValueError(f"Columnas no reconocidas: {list(df.columns)}")
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col).set_index(date_col)
    return pd.to_numeric(df[close_col], errors="coerce")

async def capturar_csv_barchart(simbolos):
    """Lógica exacta del script de Colab, adaptada para devolver un diccionario de Series."""
    resultados = {}
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-blink-features=AutomationControlled"]
        )
        try:
            for simbolo in simbolos:
                url = f"https://www.barchart.com/stocks/quotes/{simbolo}/interactive-chart"
                context = await browser.new_context(
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                    viewport={"width": 1920, "height": 1080},
                    locale="en-US"
                )
                page = await context.new_page()

                raw_text = [None]
                async def handle_response(response):
                    if "queryeod" in response.url and response.ok and raw_text[0] is None:
                        raw_text[0] = await response.text()
                page.on("response", lambda resp: asyncio.ensure_future(handle_response(resp)))

                await page.goto(url, wait_until="networkidle")
                await page.wait_for_timeout(10000)

                if raw_text[0]:
                    try:
                        serie = _parsear_respuesta(raw_text[0])
                        if serie is not None and not serie.empty:
                            resultados[simbolo] = serie
                            print(f"  ✓ {simbolo} descargado correctamente")
                        else:
                            print(f"  ✗ {simbolo} — sin datos válidos")
                    except Exception as e:
                        print(f"  ✗ {simbolo} — error parseando: {e}")
                else:
                    print(f"  ✗ {simbolo} — no se interceptó 'queryeod'")
                await context.close()
        finally:
            await browser.close()
    return resultados

def run_async_in_thread(coro, timeout=120):
    """Ejecuta la corrutina en un hilo independiente con su propio event loop."""
    result = {}
    def _runner():
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:
            result["error"] = exc
    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise TimeoutError(f"La descarga superó los {timeout} segundos.")
    if "error" in result:
        raise result["error"]
    return result.get("value")

@st.cache_data(show_spinner="🕷️ Extrayendo datos de Barchart (Puede tardar 30-60s)...", ttl=3600)
def get_barchart_data(ticker_selected):
    simbolos = BARCHART_SYMBOLS[ticker_selected]
    ensure_chromium_installed()
    with st.spinner(f"Conectando con Barchart para {', '.join(simbolos)}..."):
        try:
            cierres_dict = run_async_in_thread(capturar_csv_barchart(simbolos), timeout=120)
            if cierres_dict:
                df = pd.concat(cierres_dict, axis=1)
                df.columns = [str(col).replace('$', '') for col in df.columns]
                return df
        except Exception as e:
            st.error(f"Error crítico en el scraping: {str(e)}")
            return None
    return None

# ==========================================
# PASO 3: CÁLCULO DE INDICADORES
# ==========================================
@st.cache_data(show_spinner="🧮 Calculando indicadores de amplitud...")
def calculate_indicators(df_barchart, ticker_selected):
    SPADVDEC = pd.DataFrame(index=df_barchart.index)
    if ticker_selected == 'SPY':
        col_map = {'Avance': 'AVVT', 'Descenso': 'DVCT', 'NewHigh': 'HIGN', 'NewLow': 'LOWN'}
    else:
        col_map = {'Avance': 'AVVQ', 'Descenso': 'DVCQ', 'NewHigh': 'HIGQ', 'NewLow': 'LOWQ'}

    for new_name, old_name in col_map.items():
        if old_name in df_barchart.columns:
            SPADVDEC[new_name] = df_barchart[old_name]
        else:
            st.error(f"⚠️ Error interno: La columna {old_name} no existe en el DataFrame descargado.")
            st.stop()

    SPADVDEC['LIN'] = (SPADVDEC['Avance'] - SPADVDEC['Descenso']).cumsum()
    SPADVDEC['RATIO'] = (SPADVDEC['Avance'] - SPADVDEC['Descenso']) / (SPADVDEC['Avance'] + SPADVDEC['Descenso'])
    SPADVDEC['LINADN'] = SPADVDEC['RATIO'].cumsum()
    roll_min = SPADVDEC['LINADN'].rolling(window=21).min()
    roll_max = SPADVDEC['LINADN'].rolling(window=21).max()
    rango = roll_max - roll_min
    SPADVDEC['FORMULA'] = ((SPADVDEC['LINADN'] - roll_min) / rango.mask(rango == 0)) * 100
    SPADVDEC['ADn'] = SPADVDEC['FORMULA'].ewm(span=7).mean()
    SPADVDEC['MIMACD'] = SPADVDEC['LIN'].ewm(span=3).mean() - SPADVDEC['LIN'].ewm(span=8).mean()
    SPADVDEC['EMAMIMACD'] = SPADVDEC['MIMACD'].ewm(span=2, adjust=False).mean()
    SPADVDEC['SUMM_SHORT'] = (SPADVDEC['Avance'] - SPADVDEC['Descenso']).ewm(span=19).mean()
    SPADVDEC['SUMM_LONG'] = (SPADVDEC['Avance'] - SPADVDEC['Descenso']).ewm(span=39).mean()
    SPADVDEC['SUMM'] = (SPADVDEC['SUMM_SHORT'] - SPADVDEC['SUMM_LONG']).cumsum()
    SPADVDEC['AvanceEMA19'] = SPADVDEC['Avance'].ewm(span=19).mean()
    SPADVDEC['AvanceEMA39'] = SPADVDEC['Avance'].ewm(span=39).mean()
    SPADVDEC['McCellan'] = SPADVDEC['AvanceEMA19'] - SPADVDEC['AvanceEMA39']
    SPADVDEC['longMIMACD'] = SPADVDEC['LIN'].ewm(span=12).mean() - SPADVDEC['LIN'].ewm(span=26).mean()
    SPADVDEC['longEMAMIMACD'] = SPADVDEC['longMIMACD'].ewm(span=9).mean()
    return SPADVDEC

# ==========================================
# EJECUCIÓN DE CARGA DE DATOS
# ==========================================
with st.sidebar:
    st.title("⚙️ Configuración")
    ticker = st.selectbox("Mercado a analizar:", ["SPY", "QQQ"], index=0)
    st.markdown("---")
    st.info("💡 *La primera vez tardará ~1-2 min en instalar Chromium. Si falla, usa el menú (⋮) -> 'Clear cache' y recarga.*")

    # 1. Precio del ETF (yfinance) — SIEMPRE como base
    try:
        stock_yahoo = yf.download(ticker, start='2020-01-01', interval='1d', progress=False, auto_adjust=True)
    except Exception as exc:
        st.error(f"No se pudo descargar el precio de {ticker}: {exc}")
        st.stop()

    if stock_yahoo is None or stock_yahoo.empty:
        st.error(f"yfinance no devolvió datos para {ticker}.")
        st.stop()

    if isinstance(stock_yahoo.columns, pd.MultiIndex):
        stock_yahoo.columns = stock_yahoo.columns.get_level_values(0)

    # Si cambia el ticker, limpiar datos editados previos
    if st.session_state.get("_ticker_prev") != ticker:
        st.session_state.pop("stock_editado", None)
        st.session_state["_ticker_prev"] = ticker

    # ==========================================
    # EDITOR MANUAL DE DATOS OHLCV
    # ==========================================
    st.markdown("---")
    editar_manual = st.toggle("✏️ Editar datos manualmente (OHLCV)", value=False)

    if editar_manual:
        st.caption("Edita las celdas que quieras. Puedes **añadir filas nuevas** al final (botón `+`). El código reordenará todo por fecha al guardar.")

        # 🔑 CLAVE: si ya hay datos editados guardados, el editor los muestra a ellos (no a Yahoo)
        if "stock_editado" in st.session_state and not st.session_state["stock_editado"].empty:
            df_base_editor = st.session_state["stock_editado"].reset_index()
            # El índice al hacer reset_index() se llama "Date" o "index" según el caso
            if "Date" in df_base_editor.columns:
                df_base_editor = df_base_editor.rename(columns={"Date": "Fecha"})
            elif df_base_editor.columns[0] != "Fecha":
                df_base_editor = df_base_editor.rename(columns={df_base_editor.columns[0]: "Fecha"})
        else:
            df_base_editor = stock_yahoo.reset_index().rename(columns={"Date": "Fecha"})

        for c in ["Open", "High", "Low", "Close", "Volume"]:
            if c in df_base_editor.columns:
                df_base_editor[c] = pd.to_numeric(df_base_editor[c], errors="coerce")

        edited = st.data_editor(
            df_base_editor,
            num_rows="dynamic",
            use_container_width=True,
            height=420,
            column_config={
                "Fecha":  st.column_config.DateColumn("Fecha", format="YYYY-MM-DD", required=True),
                "Open":   st.column_config.NumberColumn("Open",  format="%.4f", min_value=0.0),
                "High":   st.column_config.NumberColumn("High",  format="%.4f", min_value=0.0),
                "Low":    st.column_config.NumberColumn("Low",   format="%.4f", min_value=0.0),
                "Close":  st.column_config.NumberColumn("Close", format="%.4f", min_value=0.0),
                "Volume": st.column_config.NumberColumn("Volume", format="%d",   min_value=0,   step=1),
            },
            key=f"editor_{ticker}",
            disabled=[]
        )

        # Info rápida: rango de fechas y nº de filas
        if not df_base_editor.empty and "Fecha" in df_base_editor.columns:
            fechas_validas = pd.to_datetime(df_base_editor["Fecha"], errors="coerce").dropna()
            if not fechas_validas.empty:
                st.caption(f"📋 Editor: **{len(df_base_editor)}** filas | "
                           f"desde **{fechas_validas.min().date()}** hasta **{fechas_validas.max().date()}**")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            aplicar = st.button("💾 Guardar y refrescar", type="primary", use_container_width=True)
        with col_b:
            restaurar = st.button("↩️ Restaurar Yahoo", use_container_width=True)
        with col_c:
            descargar = st.button("⬇️ Exportar CSV", use_container_width=True)

        # --- GUARDAR + REFRESCAR ---
        if aplicar:
            df_tmp = edited.copy()
            df_tmp = df_tmp.dropna(subset=["Fecha"])
            df_tmp["Fecha"] = pd.to_datetime(df_tmp["Fecha"], errors="coerce")
            df_tmp = df_tmp.dropna(subset=["Fecha"])

            if df_tmp.empty:
                st.error("❌ No hay filas válidas para guardar.")
            else:
                # Reordenar por fecha y eliminar duplicados (se queda el último editado)
                df_tmp = df_tmp.sort_values("Fecha").drop_duplicates("Fecha", keep="last")
                df_tmp = df_tmp.set_index("Fecha")
                df_tmp.index.name = None

                # Asegurar columnas OHLCV
                for c in ["Open", "High", "Low", "Close", "Volume"]:
                    if c not in df_tmp.columns:
                        df_tmp[c] = 0.0
                df_tmp = df_tmp[["Open", "High", "Low", "Close", "Volume"]].astype(float)
                df_tmp["Volume"] = df_tmp["Volume"].round(0)

                st.session_state["stock_editado"] = df_tmp
                st.success(f"✅ Datos guardados y ordenados ({len(df_tmp)} filas). "
                           f"Rango: {df_tmp.index.min().date()} → {df_tmp.index.max().date()}")
                
                # 🔑 FORZAR RERUN para que el gráfico se actualice inmediatamente
                st.rerun()

        # --- RESTAURAR YAHOO ---
        if restaurar:
            st.session_state.pop("stock_editado", None)
            st.info("↩️ Datos restaurados a los originales de Yahoo Finance.")
            st.rerun()

        # --- EXPORTAR CSV ---
        if descargar:
            csv = edited.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Click para descargar",
                data=csv,
                file_name=f"{ticker}_editado.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # ==========================================
    # DECIDIR QUÉ DATOS SE USAN FINALMENTE
    # ==========================================
    st.markdown("---")
    if "stock_editado" in st.session_state and not st.session_state["stock_editado"].empty:
        stock = st.session_state["stock_editado"]
        st.success(f"🛠️ Usando **datos editados** para {ticker} ({len(stock)} filas)")
    else:
        stock = stock_yahoo
        st.caption(f"📡 Usando datos originales de Yahoo Finance para {ticker}")

# 2. Datos de Barchart e Indicadores
df_barchart = get_barchart_data(ticker)
if df_barchart is None or df_barchart.empty:
    st.error("❌ No se pudieron descargar los datos de Barchart. Revisa los logs o usa 'Clear cache' y recarga.")
    st.stop()

faltan = [s.replace('$', '') for s in BARCHART_SYMBOLS[ticker] if s.replace('$', '') not in df_barchart.columns]
if faltan:
    st.warning(f"⚠️ **Advertencia:** No se obtuvieron datos para: {', '.join(faltan)}. El gráfico puede estar incompleto.")

SPADVDEC = calculate_indicators(df_barchart, ticker)

# ==========================================
# PASO 4: INTERFAZ Y GRÁFICO DINÁMICO
# ==========================================
INDICATOR_GROUPS = {
    'MIMACD + Señal': ['MIMACD', 'EMAMIMACD'],
    'McClellan Oscillator': ['McCellan'],
    'SUMM Index': ['SUMM'],
    'Long MIMACD + Señal': ['longMIMACD', 'longEMAMIMACD'],
    'ADn (Accumulation/Distribution)': ['ADn'],
    'Avances vs Descensos': ['Avance', 'Descenso'],
    'New Highs vs New Lows': ['NewHigh', 'NewLow']
}

col_chart, col_controls = st.columns([4, 1])
with col_controls:
    st.subheader("📊 Config. Paneles")
    num_panels = st.selectbox("Nº de paneles inferiores:", [1, 2, 3], index=1)
    group_names = list(INDICATOR_GROUPS.keys())
    selected_indicators = []
    default_options = ['MIMACD + Señal', 'New Highs vs New Lows', 'McClellan Oscillator']
    for i in range(num_panels):
        default_idx = group_names.index(default_options[i]) if i < len(default_options) else 0
        ind = st.selectbox(f"Panel {i+1}:", group_names, index=default_idx, key=f"ind_{i}")
        selected_indicators.append(ind)

with col_chart:
    total_rows = 1 + num_panels
    row_heights = [0.6] + [0.4 / num_panels] * num_panels
    specs = [[{"secondary_y": True}]] + [[{"secondary_y": False}]] * num_panels
    fig = make_subplots(
        rows=total_rows, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=row_heights, specs=specs
    )

    # Panel Principal
    fig.add_trace(go.Candlestick(
        x=stock.index, open=stock['Open'], high=stock['High'],
        low=stock['Low'], close=stock['Close'], name=ticker,
        increasing_line_color='#26A69A', decreasing_line_color='#EF5350'
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=stock.index, y=stock['Volume'], name='Volumen', opacity=0.3, marker_color='gray'
    ), row=1, col=1, secondary_y=True)

    # Paneles de Indicadores
    colors = ['#2962FF', '#FF6D00', '#00C853', '#D50000', '#9C27B0']
    for i, group_name in enumerate(selected_indicators):
        row_num = i + 2
        indicators_in_group = INDICATOR_GROUPS[group_name]
        for j, col_name in enumerate(indicators_in_group):
            color = colors[j % len(colors)]
            fig.add_trace(go.Scatter(
                x=SPADVDEC.index, y=SPADVDEC[col_name],
                line=dict(color=color, width=1.5), name=col_name
            ), row=row_num, col=1)

    # Layout general
    fig.update_layout(
        title=f"Análisis de Amplitud de Mercado: {ticker}",
        xaxis_rangeslider_visible=False,
        height=850,
        hovermode="x",
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig.update_yaxes(title_text="Precio", secondary_y=False, row=1, col=1)
    fig.update_yaxes(title_text="Volumen", secondary_y=True, row=1, col=1, showgrid=False)
    for i in range(num_panels):
        fig.update_yaxes(title_text=selected_indicators[i], row=i+2, col=1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    # Inyección de JavaScript para la etiqueta de precio
    js_code = """
    <script>
    function _tv() {
        var gd = document.getElementsByClassName('plotly-graph-div')[0];
        if(!gd) return setTimeout(_tv, 200);
        var lbl = document.createElement('div');
        Object.assign(lbl.style, {
            position:'absolute', right:'45px', backgroundColor:'#2a2e39',
            color:'#d1d4dc', padding:'3px 6px', borderRadius:'3px',
            fontSize:'11px', zIndex:'1000', display:'none', pointerEvents:'none'
        });
        gd.appendChild(lbl);
        gd.addEventListener('mousemove', (e) => {
            var ya = gd._fullLayout.yaxis, box = gd.getBoundingClientRect(),
            yM = e.clientY - box.top, p = ya.p2c(yM - gd._fullLayout.margin.t);
            if (p >= ya.range[0] && p <= ya.range[1]) {
                lbl.style.top = (yM - 10) + 'px';
                lbl.innerHTML = p.toFixed(2);
                lbl.style.display = 'block';
            } else lbl.style.display = 'none';
        });
        gd.addEventListener('mouseleave', () => lbl.style.display = 'none');
    }
    setTimeout(_tv, 500);
    </script>
    """

    html_str = fig.to_html(
        include_plotlyjs=True,
        config={
            'displayModeBar': True,
            'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'drawrect', 'eraseshape'],
            'displaylogo': False
        }
    )
    components.html(html_str + js_code, height=870)
