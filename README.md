# 🚀 EvoDots: Simulador Multi-Agente con Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Stable Baselines3](https://img.shields.io/badge/Stable_Baselines3-2.2.1-orange.svg)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29.1-green.svg)
![Pygame](https://img.shields.io/badge/Pygame-2.5.2-yellow.svg)

**EvoDots** es un proyecto de simulación en 2D desarrollado para demostrar habilidades Full-Stack en Machine Learning y Reinforcement Learning (RL). A lo largo del proyecto, construí entornos personalizados de `gymnasium` desde cero, diseñé funciones de recompensa (Reward Shaping), e implementé algoritmos PPO (Proximal Policy Optimization) para resolver tareas que escalan desde navegación básica hasta **cooperación multi-agente**.

<p align="center">
  <img src="media/coop_agents.gif" alt="Agentes Cooperativos" width="400"/>
</p>
<p align="center"><i>Agentes aprendiendo a coordinarse para obtener la "Comida Pesada"</i></p>

---

## 🧠 Fases del Proyecto y Currículo de Aprendizaje

El agente fue entrenado progresivamente usando **Curriculum Learning**, incrementando la complejidad del entorno en cada fase:

### 1️⃣ Fase 1 & 2: Locomoción y Entrenamiento de Línea Base
Se construyó el entorno base `DotEnv` usando Pygame. El agente (círculo azul) aprende a navegar por una cuadrícula de 40x40 para alcanzar un objetivo estático (cuadrado verde).
* **Mecánica:** Se usó un sistema de "Dense Reward Shaping" castigando cada paso y la distancia para incentivar rapidez.
* **Modelo:** PPO (`MlpPolicy`).

### 2️⃣ Fase 3: Mecánicas de Supervivencia y Currículo
El entorno evoluciona. Se añade una barra de energía que disminuye en cada acción. El objetivo pasa a ser "comida", la cual restaura energía y reaparece aleatoriamente.
* **Curriculum Learning:** En lugar de empezar desde cero, se cargan los pesos del modelo de Locomoción y se sigue entrenando en este entorno más hostil, reduciendo drásticamente los tiempos de convergencia.

### 3️⃣ Fase 4: El Salto Multi-Agente (Coordinación)
Transformación a un entorno multi-agente cooperativo (`MultiDotEnv`). 
* **Mecánica "Comida Pesada":** Se añade un segundo agente. La "Comida Pesada" dorada ahora requiere que **ambos agentes** estén adyacentes a ella simultáneamente para consumirla, forzándolos a esperarse el uno al otro.
* **Técnica:** Para mantener compatibilidad estricta con Stable-Baselines3, se aplanó el espacio de observación Multi-Agente (`pettingzoo`) y el algoritmo aprende emitiendo acciones conjuntas mediante `MultiDiscrete`, entrenando un "cerebro descentralizado" que coopera sin fisuras. Se añadieron penalizaciones anti-oscilación al "Reward Shaping" para evitar bucles de exploración infinitos.

---

## ⚙️ Instalación y Uso

Clona el repositorio e instala las dependencias:

```bash
git clone https://github.com/usuario/evodots.git
cd evodots
pip install -r requirements.txt
```

### Ejecutar las Simulaciones Visibles (Inferencia)

Puedes ver a los agentes jugar cargando los modelos pre-entrenados:

**Ver al Agente de Supervivencia (Fase 3):**
```bash
python evaluate.py
```

**Ver al Equipo Cooperativo Multi-Agente (Fase 4):**
```bash
python multi_evaluate.py
```

### Entrenar Modos desde Cero

**Entrenar Supervivencia (Con Curriculum Learning):**
```bash
python train.py
```

**Entrenar Multi-Agente (Desde cero):**
```bash
python multi_train.py
```

### Generación de Gráficos de Métricas
El proyecto utiliza curvas de aprendizaje logeadas por SB3. Para generar el gráfico del último entrenamiento:
```bash
python plot_metrics.py
```

### Generación de MEDIAS (GIFs)
Para extraer los episodios visuales en formato GIF para tu portafolio/presentación:
```bash
python generate_media.py
```
*(Los resultados se guardarán en la carpeta `media/`)*
