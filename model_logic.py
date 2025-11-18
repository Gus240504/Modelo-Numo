import pandas as pd
from sklearn.cluster import KMeans
from prophet import Prophet
import json
import warnings
from datetime import date, timedelta
from sklearn.metrics import mean_absolute_error
import numpy as np
import random
import locale
import os
from scipy.optimize import linear_sum_assignment 

warnings.simplefilter("ignore", DeprecationWarning)
warnings.simplefilter("ignore", FutureWarning)

try:
    locale.setlocale(locale.LC_TIME, 'es_PE.UTF-8')
except locale.Error:
    try:
        locale.setlocale(locale.LC_TIME, 'es_ES.UTF-8')
    except locale.Error:
        print("Advertencia: No se pudo configurar el locale a español. Se usará traducción manual.")


TRAINING_CSV_NAME = "Pre-test.csv"


TIPS_POR_ARQUETIPO = {
    "El Social": {
        "sabias_que": [
            "¿Sabías que un 30% del 'gasto hormiga' de los jóvenes se va en cafés y salidas no planificadas?",
            "Planificar un presupuesto semanal para salidas puede ayudarte a disfrutar sin afectar tus ahorros a largo plazo.",
            "Muchas apps de comida (como Rappi o PedidosYa) ofrecen descuentos y programas de lealtad que pueden reducir tus gastos.",
            "Los martes y miércoles suelen ser los días con más ofertas en cines y restaurantes.",
            "Hacer 'previa' en casa antes de salir puede reducir el costo total de una noche de fiesta en más de un 50%.",
            "Seguir las redes sociales de tus locales favoritos te puede alertar sobre 'happy hours' y promociones especiales.",
            "Las entradas a conciertos o eventos suelen ser más baratas en las fases de 'early bird' o preventa.",
            "Un presupuesto para 'diversión' no es un límite, es un permiso para gastar sin culpa hasta ese monto."
        ],
        "recomendacion_accionable": [
            "Esta semana, intenta organizar una reunión en casa en lugar de salir. ¡Es igual de divertido y más económico!",
            "Antes de tu próxima salida, establece un límite de gasto y apégate a él. ¡Cada sol cuenta!",
            "Revisa tus suscripciones de streaming. ¿Realmente usas todas? Cancelar una podría financiar tu próxima salida.",
            "Propón a tus amigos ir a un parque o hacer un picnic. Es un plan social de bajo costo y muy diferente.",
            "La próxima vez que salgas a comer, busca menús o platos para compartir en lugar de que cada uno pida por separado.",
            "Usa Yape o Plin para dividir la cuenta al instante y evitar confusiones o que uno termine pagando de más.",
            "Busca eventos gratuitos en tu ciudad: ferias, conciertos al aire libre, exposiciones. Hay más de los que crees.",
            "Designa un día de la semana como 'día de no gastar en salidas' para equilibrar tu presupuesto."
        ]
    },
    "El Rutinario": {
        "sabias_que": [
            "¿Sabías que comparar precios de transporte público vs. apps de movilidad puede generar un ahorro de hasta 20% mensual?",
            "Preparar tu almuerzo en casa en lugar de comprarlo puede ahorrarte más de S/ 50 a la semana.",
            "Automatizar el pago de tus gastos fijos te ayuda a evitar recargos y a tener un mejor control de tu flujo de caja.",
            "El costo de un café diario de S/ 8 puede sumar más de S/ 2000 al año.",
            "Llevar snacks desde casa evita compras impulsivas por hambre durante el día.",
            "Las horas punta en apps de transporte suelen ser entre 7-9 am y 5-7 pm. Viajar fuera de ese horario puede ser más barato.",
            "Revisar tus estados de cuenta mensuales te ayuda a detectar pequeños gastos recurrentes que podrías eliminar."
        ],
        "recomendacion_accionable": [
            "Esta semana, intenta caminar o usar una bicicleta para uno de tus trayectos cortos. Ahorrarás dinero y harás ejercicio.",
            "Dedica el domingo a preparar algunos almuerzos o bases de comida para la semana. Notarás la diferencia en tu billetera.",
            "Busca una app para compartir viajes (carpooling) con compañeros de estudio o trabajo. Podrían reducir los costos a la mitad.",
            "Prueba un 'desafío sin gastos' por un día esta semana. Solo puedes usar lo que ya tienes.",
            "Si usas transporte público, recarga tu tarjeta con un monto semanal fijo para controlar mejor ese gasto.",
            "Cancela el delivery y recoge tu comida tú mismo si el restaurante está cerca. Te ahorrarás el costo de envío.",
            "Lleva siempre una botella de agua reutilizable. Evitarás comprar bebidas constantemente."
        ]
    },
    "El Cazador de Ofertas": {
        "sabias_que": [
            "Las extensiones de navegador como Honey o Cuponatic pueden encontrar descuentos automáticamente antes de que compres online.",
            "¿Sabías que muchas suscripciones ofrecen planes anuales con un descuento significativo en comparación con el pago mensual?",
            "Revisar tus suscripciones cada 3 meses te asegura que solo estás pagando por los servicios que realmente valoras y utilizas.",
            "El 'modo incógnito' de tu navegador a veces puede mostrarte precios más bajos en vuelos y hoteles.",
            "Los días como Cyber Monday o Black Friday son ideales para planificar compras grandes de tecnología o ropa.",
            "Muchas tiendas ofrecen un descuento en tu primera compra si te suscribes a su boletín.",
            "Comparar el 'precio por unidad' o 'precio por kilo' en el supermercado te ayuda a identificar la verdadera oferta."
        ],
        "recomendacion_accionable": [
            "Antes de tu próxima compra online, busca en al menos dos tiendas diferentes. Podrías sorprenderte con la diferencia de precios.",
            "Haz una lista de tus suscripciones actuales y pregúntate: '¿Pagaría por esto si tuviera que contratarlo de nuevo hoy?'.",
            "Considera usar planes familiares o compartir cuentas con amigos o familiares para servicios de streaming y música.",
            "Crea una 'lista de deseos' para compras no esenciales. Antes de comprar algo, añádelo a la lista y espera 30 días.",
            "Sigue a tus marcas favoritas en redes sociales para ser el primero en enterarte de sus liquidaciones y ofertas.",
            "Usa apps de cashback que te devuelven un porcentaje del dinero de tus compras online.",
            "Revisa la sección de 'liquidación' o 'clearance' en las tiendas online. A menudo hay tesoros escondidos."
        ]
    },
    "El Fan del Bienestar": {
        "sabias_que": [
            "¿Sabías que muchos gimnasios ofrecen descuentos para estudiantes o por pago adelantado de varios meses?",
            "Comprar frutas y verduras de temporada en el mercado local es a menudo más económico y saludable que en el supermercado.",
            "Existen muchas apps gratuitas de ejercicio y meditación que ofrecen rutinas de alta calidad sin costo.",
            "Las proteínas vegetales como las lentejas o garbanzos suelen ser mucho más económicas que las de origen animal.",
            "Invertir en un buen par de zapatillas para correr puede ser más rentable a largo plazo que pagar una membresía de gimnasio que no usas.",
            "El estrés financiero también afecta tu bienestar. Tener un plan de ahorro puede reducir la ansiedad.",
            "Muchas municipalidades ofrecen clases grupales gratuitas de yoga, baile o aeróbicos en los parques."
        ],
        "recomendacion_accionable": [
            "Investiga si tu centro de estudios tiene un gimnasio o instalaciones deportivas gratuitas o a bajo costo para estudiantes.",
            "Esta semana, intenta cocinar una nueva receta saludable en casa en lugar de pedir comida. Tu cuerpo y tu bolsillo te lo agradecerán.",
            "Busca videos de rutinas de ejercicio en YouTube. Puedes encontrar entrenamientos excelentes sin pagar una membresía.",
            "Diseña un menú semanal saludable antes de ir al mercado. Te ayudará a comprar solo lo necesario y evitar desperdicios.",
            "Prueba la 'regla de las 24 horas': si quieres comprar un artículo de bienestar no esencial, espera 24 horas antes de decidir.",
            "En lugar de unirte a un gimnasio caro, busca uno más pequeño en tu barrio o considera la calistenia en un parque.",
            "Crea un 'fondo de bienestar' con un pequeño ahorro semanal para cubrir gastos relacionados a tu salud física y mental."
        ]
    },
    "Arquetipo Desconocido": {
         "sabias_que": [
            "Registrar tus gastos diariamente, aunque sea por una semana, te da una visión clara de a dónde se va tu dinero.",
            "Establecer una pequeña meta de ahorro, como S/ 20 a la semana, es un gran primer paso para construir un hábito financiero sólido."
        ],
        "recomendacion_accionable": [
            "Empieza hoy: anota cada sol que gastes. Al final del día, revisa la lista. ¿Hay alguna sorpresa?",
            "Abre una cuenta de ahorros separada y transfiérele una pequeña cantidad de dinero ahora mismo. ¡El primer paso es el más importante!"
        ]
    }
}

# ==============================================================================
# FASE 1: ENTRENAMIENTO DE MODELOS
# ==============================================================================

def train_kmeans_model(df_training):
    """
    Entrena el modelo K-Means y genera un mapa de clusters dinámico y preciso
    utilizando una lógica de mapeo por distancia a perfiles ideales.
    """
    print("--- Entrenando modelo de segmentación K-Means... ---")

    profiles = df_training[df_training['tipo'] == 'gasto'].pivot_table(
        index='id_usuario', columns='categoria', values='monto', aggfunc='sum'
    ).fillna(0)


    expected_categories = ['Comida', 'Entretenimiento', 'Salud', 'Suscripciones', 'Transporte']
    missing_cols = set(expected_categories) - set(profiles.columns)
    for col in missing_cols:
        profiles[col] = 0.0

    profiles = profiles[expected_categories]

    kmeans = KMeans(n_clusters=4, random_state=42, n_init='auto')
    kmeans.fit(profiles)

    print(f"Métrica de Evaluación (Inercia): {kmeans.inertia_:.2f}")

    cluster_centers = kmeans.cluster_centers_
    feature_names = list(profiles.columns) 


    ideal_profiles_dict = {
        'El Social':           {'Comida': 0.30, 'Entretenimiento': 0.50, 'Salud': 0.05, 'Suscripciones': 0.05, 'Transporte': 0.10},
        'El Rutinario':        {'Comida': 0.40, 'Entretenimiento': 0.03, 'Salud': 0.02, 'Suscripciones': 0.05, 'Transporte': 0.50},
        'El Cazador de Ofertas': {'Comida': 0.25, 'Entretenimiento': 0.30, 'Salud': 0.05, 'Suscripciones': 0.30, 'Transporte': 0.10},
        'El Fan del Bienestar':  {'Comida': 0.30, 'Entretenimiento': 0.05, 'Salud': 0.40, 'Suscripciones': 0.10, 'Transporte': 0.15}
    }

    ideal_profiles_list = []
    archetype_order = list(ideal_profiles_dict.keys()) 
    for name in archetype_order:
        profile = ideal_profiles_dict[name]
        ordered_profile = [profile.get(feature, 0.0) for feature in feature_names]
        ideal_profiles_list.append(ordered_profile)
    ideal_profiles_np = np.array(ideal_profiles_list)

    total_spend_per_center = cluster_centers.sum(axis=1, keepdims=True)
    total_spend_per_center[total_spend_per_center == 0] = 1
    normalized_centers = cluster_centers / total_spend_per_center


    cost_matrix = np.zeros((len(normalized_centers), len(ideal_profiles_np)))
    for i in range(len(normalized_centers)):
        for j in range(len(ideal_profiles_np)):
             if len(normalized_centers[i]) == len(ideal_profiles_np[j]):
                 cost_matrix[i, j] = np.sum((normalized_centers[i] - ideal_profiles_np[j])**2)
             else:
                 print(f"ERROR CRÍTICO: Discrepancia de dimensiones al calcular distancia - Centro {i} ({len(normalized_centers[i])}), Ideal {j} ({len(ideal_profiles_np[j])})")
                 cost_matrix[i, j] = np.inf 

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    dynamic_cluster_map = {}
    print("\nAnálisis de Mapeo por 'Distancia a Perfil Ideal':")
    for cluster_idx, archetype_idx in zip(row_ind, col_ind):
        if archetype_idx < len(archetype_order):
            archetype_name = archetype_order[archetype_idx]
            dynamic_cluster_map[cluster_idx] = archetype_name
            print(f"  - Cluster {cluster_idx} asignado -> '{archetype_name}' (Distancia: {cost_matrix[cluster_idx, archetype_idx]:.4f})")
        else:
             print(f"  - ERROR: Índice de arquetipo inválido {archetype_idx} para cluster {cluster_idx}")
             dynamic_cluster_map[cluster_idx] = f"Cluster Error Mapeo {cluster_idx}"

    assigned_clusters = set(row_ind)
    all_clusters = set(range(len(normalized_centers)))
    unassigned_clusters = all_clusters - assigned_clusters
    for cluster_idx in unassigned_clusters:
         dominant_feature_index = np.argmax(normalized_centers[cluster_idx])
         dominant_category = feature_names[dominant_feature_index]
         fallback_name = f"Perfil Mixto ({dominant_category})"
         dynamic_cluster_map[cluster_idx] = fallback_name
         print(f"  - Advertencia: Cluster {cluster_idx} no asignado por distancia, fallback a '{fallback_name}'")

    print("\nMapa de arquetipos final:")
    print(dynamic_cluster_map)
    print("✅ Modelo K-Means entrenado y listo.")

    return kmeans, dynamic_cluster_map

# ==============================================================================
# FASE 2: PREDICCIÓN CON DATOS NUEVOS
# ==============================================================================

def get_recommendation(trained_kmeans_model, cluster_map, new_data):
    """
    Genera una recomendación para un usuario basándose en el estilo de gasto (proporciones).
    NO REQUIERE id_usuario en los datos de entrada.
    """
    print("\n--- Generando recomendación con datos nuevos (anónimos)... ---")

    if not new_data:
        print("Advertencia: No se recibieron datos nuevos para la predicción.")
        # Devolver un JSON indicando el problema
        return {"error": "No new data provided", "message": "Se requiere al menos una transacción."}

    df_new = pd.DataFrame(new_data)
    # Validar y convertir fechas, manejar errores si el formato es incorrecto
    try:
        df_new['fecha'] = pd.to_datetime(df_new['fecha'])
    except ValueError as e:
        print(f"Error al convertir fechas en los datos nuevos: {e}")
        return {"error": "Invalid date format", "message": "Asegúrate que las fechas estén en formato YYYY-MM-DD."}
        

    try:
        df_gastos = df_new[df_new['tipo'] == 'gasto']
        new_profile_series = df_gastos.groupby('categoria')['monto'].sum()
        new_profile = pd.DataFrame(new_profile_series).T.fillna(0)

        model_features = trained_kmeans_model.feature_names_in_

        for col in model_features:
            if col not in new_profile:
                new_profile[col] = 0.0
        new_profile = new_profile[list(model_features)]


        new_profile_values = new_profile.values[0] 
        total_new_spend = new_profile_values.sum()
        if total_new_spend == 0: total_new_spend = 1
        normalized_new_profile = new_profile_values / total_new_spend

        cluster_centers = trained_kmeans_model.cluster_centers_.astype(float)
        total_spend_per_center = cluster_centers.sum(axis=1, keepdims=True)
        total_spend_per_center[total_spend_per_center == 0] = 1
        normalized_centers = cluster_centers / total_spend_per_center

        distances = np.linalg.norm(normalized_centers - normalized_new_profile.reshape(1, -1), axis=1)
        predicted_cluster_index = np.argmin(distances)
        user_archetype = cluster_map.get(predicted_cluster_index, "Arquetipo Desconocido")

    except Exception as e:
         print(f"Error crítico durante la predicción del arquetipo: {e}")
         if 'new_profile' not in locals() or new_profile.empty:
             print("Causa probable: No se encontraron transacciones de 'gasto' en los datos.")
             user_archetype = "Arquetipo Desconocido" 
         else:
             user_archetype = "Error en Predicción" 

    prophet_df = df_new.groupby('fecha')['monto'].sum().reset_index()
    prophet_df.rename(columns={'fecha': 'ds', 'monto': 'y'}, inplace=True)

    dia_pico_str, gasto_estimado, mensaje_semanal = "No disponible", 0.0, "Datos insuficientes para pronóstico."
    mae_text = "No calculado"

    if len(prophet_df['ds'].unique()) > 1: # Se necesita al menos 2 fechas distintas
        time_span_days = (prophet_df['ds'].max() - prophet_df['ds'].min()).days
        # Activar estacionalidad semanal solo si hay al menos una semana de datos
        use_weekly_seasonality = time_span_days >= 6 

        print(f"Rango de datos para Prophet: {time_span_days+1} días. Estacionalidad semanal activada: {use_weekly_seasonality}")

        try:
            prophet_model = Prophet(
                growth='flat', # Asumir crecimiento plano, más estable con pocos datos
                weekly_seasonality=use_weekly_seasonality,
                daily_seasonality=False, # Generalmente no útil para gastos diarios
                yearly_seasonality=False # No relevante con pocos datos
            )
            prophet_model.fit(prophet_df)

            future = prophet_model.make_future_dataframe(periods=7)
            forecast = prophet_model.predict(future)

            # Asegurar que las predicciones no sean negativas
            forecast['yhat'] = forecast['yhat'].clip(lower=0)
            forecast['yhat_lower'] = forecast['yhat_lower'].clip(lower=0)
            forecast['yhat_upper'] = forecast['yhat_upper'].clip(lower=0)


            # Calcular MAE sobre los datos de entrada (qué tan bien se ajusta al pasado)
            forecast_actual = forecast[forecast['ds'].isin(prophet_df['ds'])]
            if not forecast_actual.empty and len(forecast_actual) == len(prophet_df):
                try:
                    y_true_prophet = prophet_df['y']
                    y_pred_prophet = forecast_actual['yhat']
                    mae = mean_absolute_error(y_true_prophet, y_pred_prophet)
                    mae_text = f"{mae:.2f}"
                    print(f"Métrica de Evaluación (MAE del Pronóstico sobre datos vistos): {mae_text}")
                except Exception as e:
                    print(f"No se pudo calcular el MAE: {e}")
            else:
                print("No se pudo calcular el MAE: Discrepancia en fechas o predicciones.")


            # Encontrar el día de mayor gasto en el *futuro* pronosticado
            pronostico_futuro = forecast[forecast['ds'].dt.date > date.today()]
            if not pronostico_futuro.empty:
                dia_mayor_gasto = pronostico_futuro.loc[pronostico_futuro['yhat'].idxmax()]
                dia_pico_str_en = dia_mayor_gasto['ds'].strftime('%A, %d de %B')

                # Traducción manual robusta
                translation_map = {
                    'Monday': 'Lunes', 'Tuesday': 'Martes', 'Wednesday': 'Miércoles',
                    'Thursday': 'Jueves', 'Friday': 'Viernes', 'Saturday': 'Sábado',
                    'Sunday': 'Domingo', 'January': 'Enero', 'February': 'Febrero',
                    'March': 'Marzo', 'April': 'Abril', 'May': 'Mayo', 'June': 'Junio',
                    'July': 'Julio', 'August': 'Agosto', 'September': 'Septiembre',
                    'October': 'Octubre', 'November': 'Noviembre', 'December': 'Diciembre'
                }
                dia_pico_str = dia_pico_str_en
                for en, es in translation_map.items():
                    dia_pico_str = dia_pico_str.replace(en, es)

                gasto_estimado = round(float(dia_mayor_gasto['yhat']), 2)
                mensaje_semanal = f"¡Atención! Para la próxima semana, tu día de mayor gasto podría ser el {dia_pico_str}. ¡Planifícalo!"
            else:
                mensaje_semanal = "No hay predicciones para fechas futuras."
                dia_pico_str = "No disponible" 

        except Exception as e:
            print(f"Error al entrenar o predecir con Prophet: {e}")
            mensaje_semanal = "Error al generar pronóstico."
            dia_pico_str = "Error"
    else:
        print("Rango de datos: 1 día. No se puede generar pronóstico.")


    mensaje_arquetipo = f"Basado en tus gastos recientes, tu perfil es de '{user_archetype}'. ¡Sigue así!"

    consejos = TIPS_POR_ARQUETIPO.get(user_archetype, TIPS_POR_ARQUETIPO["Arquetipo Desconocido"])
    sabias_que = random.choice(consejos["sabias_que"])
    recomendacion_accionable = random.choice(consejos["recomendacion_accionable"])

    output = {

        "arquetipo_detectado": user_archetype,
        "analisis_semanal": {
            "dia_pico_pronosticado": dia_pico_str,
            "gasto_estimado_pico": gasto_estimado
        },
        "metricas_evaluacion": { 
            "mae_prophet_ajuste": mae_text
        },
        "recomendaciones_generadas": [
            {"tipo": "PREPARACION_SEMANAL", "mensaje": mensaje_semanal},
            {"tipo": "CONSEJO_GENERAL_ARQUETIPO", "mensaje": mensaje_arquetipo}
        ],
        "consejos_adicionales": {
            "sabias_que": sabias_que,
            "recomendacion_accionable": recomendacion_accionable
        }
    }
    return output

TIPS_POR_INGRESO = {
    "para_ahorrar": [
        # --- 20 Consejos de AHORRO ---
        "¡Recibiste dinero! Transfiere el 10% a una meta de ahorro en tu app (Yape, Plin) ANTES de gastar nada.",
        "Lleva snacks (fruta, galletas) desde tu casa a la academia. Evitarás comprar en la tienda de la esquina, que siempre es más caro.",
        "¡El tomatodo es tu mejor amigo! Llénalo con agua. Comprar una botella de agua o gaseosa diaria es un gasto hormiga enorme.",
        "Fija un presupuesto semanal para tus 'menús'. Si el menú promedio es S/ 9, no te pases a uno de S/ 15 solo por antojo.",
        "Ese café diario para 'mantenerte despierto' suma. Intenta preparar café pasado en casa y llévalo en un termo.",
        "Recarga tu tarjeta del Metropolitano o Metro con el monto exacto de la semana. Así no usas ese saldo para 'compritas'.",
        "Antes de sacar fotocopias (separatas), pregunta en grupos de WhatsApp o Telegram si alguien ya las tiene en PDF.",
        "¿Quieres comprar ropa nueva? Espera a los 'Cyber' o liquidaciones de fin de mes. Nunca compres a precio completo si no urge.",
        "Aplica la 'regla de las 24 horas': si ves algo que quieres (un videojuego, zapatillas), espera 24 horas. Si aún lo quieres, evalúalo.",
        "Las 'previas' en casa de un amigo son un clásico de ahorro. Gastarás mucho menos que yendo directo a una fiesta con 'cover'.",
        "Revisa tus suscripciones de streaming (Netflix, Spotify, etc.). ¿Puedes compartir un plan familiar con tus amigos o familia?",
        "Usa Yape/Plin para dividir la cuenta al instante en las salidas. Que no te toque 'apechugar' por el que 'se olvidó' la billetera.",
        "Si la academia está a 10-15 cuadras, camina. Ahorras el pasaje de 'micro' y despejas tu mente antes del examen.",
        "Evita las bebidas energéticas. Son caras y malas para tu salud. Un plátano te da más energía y es más barato.",
        "Propón planes gratis a tus amigos: ir al parque, jugar en casa, caminar por el malecón, ver pelis en Discord.",
        "Nombra tus ahorros. 'Ahorro para mi laptop', 'Ahorro matrícula U', 'Ahorro viaje post-ingreso'. Te motivará a no tocarlos.",
        "¿Vas a una 'cabina' o 'lan center'? Ponte un límite de tiempo (y dinero) antes de empezar a jugar.",
        "No te gastes todo el ingreso en el 'tonazo' del fin de semana. Guarda al menos la mitad para tus gastos fijos de la semana.",
        "Compara precios de menús. El restaurante a una cuadra más de la academia puede ser S/ 2 más barato. ¡Al mes, es un montón!",
        "Piensa en esto: cada sol que ahorras hoy es un sol menos que tendrás que pedirle a tus padres para la matrícula."
    ],
    "para_generar_mas": [
        # --- 20 Consejos para GENERAR MÁS ---
        "¿Eres 'trome' en Mates o Letras? ¡Ofrece clases de nivelación a chicos de colegio! Es el 'cachuelo' preuniversitario clásico.",
        "Organiza tus resúmenes, apuntes y 'banco de preguntas'. Digitalízalos y véndelos como 'pack de ingreso' a otros postulantes.",
        "Vende cosas que ya no usas: libros de colegio, ropa, tu Play 4 antiguo. Usa Marketplace o Vinted.",
        "¿Sabes hacer buenos postres? Prepara 'brownies', 'chocotejas' o 'queques' y véndelos en tu salón de la academia.",
        "¿Eres bueno en LoL, Valorant o Dota? Ofrece 'coaching' (enseñar) a jugadores de rangos más bajos por un pago.",
        "Si sabes diseñar (aunque sea en Canva), editar videos (CapCut) o dibujar, ofrece tus servicios en grupos de Facebook o a pequeños negocios.",
        "Aprende a reparar celulares o formatear laptops con tutoriales de YouTube. Es un servicio que tus tíos y vecinos siempre necesitarán.",
        "Pasea perros en tu vecindario o condominio en tus horas libres. Pagan bien y te relaja.",
        "En tus 'vacaciones' entre ciclos de la academia, busca un trabajo de medio tiempo (Starbucks, cine, fast food). Pagan planilla.",
        "Si sabes de redes, ofrece administrar el Instagram o TikTok de la bodega, peluquería o restaurante de tu barrio.",
        "Recopila exámenes pasados de admisión, resuélvelos bien y vende los solucionarios.",
        "¿Tienes bici? En tus ratos libres puedes hacer 'delivery' con apps. Solo hazlo con mucho cuidado y en zonas seguras.",
        "Aprende lo básico de Google Ads o Facebook Ads en YouTube. Muchos pequeños negocios pagarían por ese servicio.",
        "Personaliza zapatillas, polos o 'cases' de celular si tienes talento artístico. Véndelos por Instagram.",
        "Si tienes tiempo, ayuda a tus vecinos con sus compras o a hacer trámites por una propina.",
        "Crea contenido en TikTok/YouTube sobre tu proceso de estudio. Si creces, puedes monetizar con marcas de academias o útiles.",
        "Compra snacks, dulces o audífonos al por mayor en el Centro de Lima y revéndelos al menudeo en tu salón.",
        "Si sabes inglés, ofrece servicios de traducción de textos o ayuda con tareas de inglés a chicos de colegio.",
        "Aprovecha la campaña de Navidad. Se necesita gente para envolver regalos o vender en ferias.",
        "Invierte ese ingreso en un curso corto (online y gratis) de una habilidad demandada: Excel, Python básico, o un nuevo idioma."
    ]
}

def get_income_recommendation():
    """
    Genera un conjunto de consejos aleatorios para cuando un usuario registra un ingreso.
    """
    print("--- Generando recomendación por ingreso... ---")
    
    # Elegir un consejo aleatorio de cada categoría
    consejo_ahorro = random.choice(TIPS_POR_INGRESO["para_ahorrar"])
    consejo_generar = random.choice(TIPS_POR_INGRESO["para_generar_mas"])
    
    # Formatear la salida de manera similar al JSON original
    output = {
        "tipo_recomendacion": "FELICITACION_POR_INGRESO",
        "mensaje_principal": "¡Felicidades por ese ingreso! Es un gran paso para tu salud financiera.",
        "consejos_adicionales": {
            "recomendacion_ahorro": consejo_ahorro,
            "recomendacion_generar_mas": consejo_generar
        }
    }
    return output