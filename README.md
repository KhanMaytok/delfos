# Delfos

Delfos lleva los países de Victoria 3 de 1836 a la geografía de los dos PNG de origen. El mapa usa el tramo central del heightmap para alinearlo con las costas de `mercator.png`. La distribución agrupa los estados por su propietario inicial predominante y conserva las provincias de cada estado compartido.

El mod contiene 676 regiones estatales terrestres, 248 de ellas costeras. Los colores de provincia conservan los identificadores de la instalación de Victoria 3 1.15.3. La vista previa política usa colores propios y abreviaturas de país.

## Arranque

Activa **Delfos** en un playset del launcher e inicia una partida nueva de 1836. El mapa modifica provincias, regiones estatales, puertos y edificios costeros iniciales. Los nombres históricos de países y estados se conservan.

## Regeneración

El generador lee la instalación del juego indicada en `delfos.code-workspace`. Ejecuta estos comandos desde la raíz del mod con los dos PNG originales disponibles.

```powershell
python -m pip install Pillow numpy scipy
python -B tools/build_map.py 'D:/Mirror/Downloads/planet_old/heightmap_8k_16x9.png' 'D:/Mirror/Downloads/planet_old/mercator.png'
python -B tools/build_textures.py 'D:/Mirror/Downloads/planet_old/mercator.png'
python -B tools/adjust_coastal_buildings.py
python -B tools/build_travel_network.py
```

Las fronteras se generan por área y con una semilla fija. La red marítima y las conexiones terrestres entre núcleos se generan desde el nuevo mapa. Quedan pendientes los canales históricos, los cauces y parte de la decoración con coordenadas del mapa base.
