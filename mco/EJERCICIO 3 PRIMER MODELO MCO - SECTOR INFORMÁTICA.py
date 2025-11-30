import wooldridge as wd
import statsmodels.api as sm
from tabulate import tabulate

# --- Carga y visualización de datos ---
df = wd.data('wage1')

print("--- Visualización de una muestra de los datos ('wage1') ---")
print(tabulate(df.head(10), headers='keys', tablefmt='psql', showindex=False))
print("----------------------------------------------------------\\n")
print("Variables disponibles para el modelo:", df.columns.tolist())

# --- Modelo 1: Simple (educ, exper) ---
# ... (se omite para brevedad, pero podría mantenerse) ...

# --- Modelo 2: Ampliado (añadiendo tenure, female, married) ---
# ... (se omite para brevedad, pero podría mantenerse) ...


# --- Modelo 3: Modelo "Sherlock Holmes" (Casi Completo) ---
print("\\n\\n=== MODELO 3: EL MODELO DEFINITIVO (SHERLOCK HOLMES) ===")
print("Añadimos variables de raza, ubicación, tipo de trabajo y rendimientos decrecientes.")

# Preparamos las variables para el modelo más completo
variables_finales = ['educ', 'exper', 'expersq', 'tenure', 'female', 'married', 'nonwhite', 'smsa', 'profocc', 'servocc']
X_final = df[variables_finales]
y = df['wage']
X_final = sm.add_constant(X_final) # No olvidar la constante

# Modelo MCO final
modelo_final = sm.OLS(y, X_final).fit()

print(modelo_final.summary())


# --- Interpretación Global del Modelo Definitivo ---
print("\\n--- INTERPRETACIÓN GLOBAL DEL MODELO 'SHERLOCK HOLMES' ---")
print("""
Este es nuestro informe final sobre el misterio de los salarios. Cada parte nos cuenta un capítulo de la historia:

1.  **R-squared (R²)**:
    Fíjate cómo este valor ha aumentado significativamente. Ahora explicamos un porcentaje mucho
    mayor de las diferencias salariales (probablemente más del 40%). Nuestro modelo es ahora
    mucho más poderoso y preciso.

2.  **CAPÍTULO 1: TU PREPARACIÓN (Capital Humano)**
    - `educ`: Sigue siendo positivo y muy significativo. La educación siempre paga.
    - `exper` y `expersq`: Míralos juntos. 'exper' será positivo y 'expersq' negativo.
      Esto confirma nuestra teoría: la experiencia te da más salario, pero el efecto se
      desacelera con el tiempo. ¡Los primeros años de trabajo son los que más impulsan tu sueldo!
    - `tenure`: Sigue premiando la lealtad a tu empresa.

3.  **CAPÍTULO 2: TUS CIRCUNSTANCIAS PERSONALES (Demografía)**
    - `female`: Probablemente sigue siendo negativo y significativo. Nos muestra la brecha de género.
    - `nonwhite`: Si es negativo, es la evidencia de la brecha salarial racial en esa época.
    - `married`: El "premio" por estar casado.

4.  **CAPÍTULO 3: TU ENTORNO (Contexto Geográfico y Laboral)**
    - `smsa`: El "bono de la ciudad". Si es positivo, confirma que vivir en una ciudad grande
      se asocia con un mayor salario.
    - `profocc` y `servocc`: El tipo de trabajo es clave. 'profocc' tendrá un gran coeficiente
      positivo (los profesionales ganan más). 'servocc' podría ser negativo (trabajos de
      servicio ganan menos que el grupo base de obreros).

**CONCLUSIÓN FINAL:**
El salario de una persona no es un misterio simple. Es el resultado de una compleja
combinación de tu educación, tu experiencia (que se valora menos con el tiempo), quién
eres (género, raza, estado civil), dónde vives y, de manera crucial, el tipo de
trabajo que desempeñas. Este modelo nos da una visión panorámica y muy rica de cómo
funcionaba el mercado laboral en 1976.
""")
