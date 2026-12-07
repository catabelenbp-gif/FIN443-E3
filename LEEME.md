# FIN443 — Herramienta E3 de riesgo
Catalina Barraza Ponce | Examen E3 Parte B

## Objetivo
Analiza pérdidas diarias y backtesting, cobertura con opciones, sensibilidad de bonos a tasas y evidencia de habilidad frente al mercado. Compara volatilidad histórica, EWMA y GARCH fuera de muestra.

## Instalación
Requiere Python 3 (3.10 o superior recomendado). Desde la terminal, en la carpeta del repositorio:

```bash
python -m pip install -r requirements.txt
```
En macOS use `python3` si `python` no existe (y sustituya también en los comandos siguientes).

## Ejecución
Descomprima la base oficial en una carpeta hermana llamada `base_E3`, fuera del repositorio. Los 13 CSV deben quedar directamente dentro de esa carpeta. Desde el repositorio:

```bash
python herramienta_E3.py ../base_E3 21682306-0 ../salida_E3
```
El RUT es un argumento: se puede sustituir por cualquier RUT existente en carteras_E3.csv. No se modifica la base. Se crean `resultados_E3.csv` (30 métricas, orden oficial, punto decimal, fracciones) y `backtest_E3.csv` (diagnóstico complementario).

## Metodología
D4: versiones máximas, vigencia del ticker, exclusión post salida, FX anterior disponible, splits y dividendos, retornos finales, días sin retorno con cero para la cartera, pesos fijos e índice equiponderado de emisores con retorno. VaR/ES sobre pérdidas, ventana móvil sin anticipación, Kupiec y Christoffersen.
D5: retorno de precio separado del total, curva NSS por grilla y mínimos cuadrados, tasas continuas según convención de cada fila, Black-Scholes con volatilidad GARCH media al horizonte, collar de prima neta cero, descuento de flujos y sensibilidad por diferencias centrales.
D6: tasa T-bill válida anterior, t clásico y Newey-West Bartlett, regresión de excesos, GARCH por grilla de máxima verosimilitud en muestra y QLIKE fuera de muestra.

## Verificación
La asistencia IA ejecutó el programa sobre la base oficial con el RUT de la autora y otro RUT de la tabla: ambos generaron 30 métricas finitas en aproximadamente 6 segundos cada uno. Se comprobó el orden oficial y las propiedades del comprobador mediante Python. El comprobador R oficial debe ejecutarse en el equipo de la autora porque el entorno de generación no dispone de R:

```bash
Rscript probar_mi_E3.R "python herramienta_E3.py" ../base_E3 21682306-0
```
El comprobador se descarga del curso y se coloca junto al código. En Mac, si corresponde, use `python3` dentro de las comillas. Pasar las pruebas no certifica la exactitud frente al corrector.

## Limitaciones
VaR histórico depende de la representatividad de la muestra; los modelos no garantizan cobertura en crisis. Black-Scholes supone dinámica y parámetros simplificados; la curva NSS y el shock paralelo no capturan todos los riesgos. El alfa no demuestra causalidad ni habilidad futura. La adaptación a Python puede presentar diferencias numéricas respecto de la pauta R; no se dispone de resultados oficiales E3 para contrastar la tolerancia.

## Uso de IA y fuentes
Se utilizó ChatGPT para adaptar a Python e integrar las pautas comentadas oficiales D4 y D5 publicadas después de la corrección y las fórmulas del enunciado D6, ejecutar pruebas, documentar y preparar el memo. No se afirma que la autora haya ejecutado aún las pruebas en su equipo. Ver `prompts_E3.md`. No se incluyen datos del curso.
