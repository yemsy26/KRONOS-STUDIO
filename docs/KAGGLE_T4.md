# KRONOS en dos T4

Con el alias SSH `kaggle-gpu` conectado, ejecuta `.venv\Scripts\python.exe scripts\kaggle\launch.py`. La interfaz de este modo usa [el puerto 8091](http://127.0.0.1:8091). El acceso anterior en 8090 conserva la configuración local y puede usar la GPU del PC.

El lanzador comprueba el servidor y prepara el entorno si falta. Requiere acceso a GitHub, PyPI y Hugging Face desde Kaggle. Al reiniciar la sesión se pueden perder tanto el entorno como los pesos. Si solo cambia el túnel, actualiza el alias y vuelve a abrir el lanzador. El instalador conserva las descargas parciales y verifica los pesos antes de usarlos.

El límite para los pesos en disco es de 16 GB. Wan A14B utiliza dos expertos Q4 de 8,75 GB cada uno. Solo uno se guarda en disco. El otro y el codificador UMT5 Q5 usan 12,9 GB de memoria compartida en `/dev/shm/kronos`, dentro de la RAM del servidor. El equipo necesita al menos 14 GB disponibles en esa unidad antes de preparar Wan. La caché de cada etapa se sustituye al cambiar entre imagen, vídeo y ambiente. Esto reduce el pico de almacenamiento, pero puede requerir unos 42 GB de transferencia acumulada por producción desde cero. Las tomas consecutivas comparten los pesos.

- La T4 0 procesa Z-Image, Wan 2.2 A14B en GGUF Q4_K_S, RIFE, MMAudio y SPAN. ComfyUI usa FP16, descarga parcial a RAM y una reserva de 1,25 GB.
- La T4 1 compone con MusicGen Stereo Medium. En escenas de diálogo con varias tomas empieza en paralelo al vídeo. Las tomas enlazadas se generan en orden para que cada una empiece con el último fotograma de la anterior.
- Ollama, las voces, MuseTalk, el control de rostros, la mezcla y la exportación se ejecutan en la CPU del PC. La primera versión remota está dirigida al flujo de vídeo de cine. No incluye los motores de edición FLUX o SDXL ni los cambios de ángulo que requieren FLUX.
- Los modelos y la caché están en `/tmp/kronos`. El código se prepara en `/kaggle/working/kronos`. El MP4 se termina en la carpeta habitual de KRONOS en el PC y se copia a `/kaggle/working`. El servidor recibe por SSH los textos de generación y los medios necesarios para el procesamiento. No se copia la base de datos, el archivo de configuración ni las claves.

Si la conexión falla, el lanzador T4 no inicia un ComfyUI local. El modo remoto necesita ambos dispositivos, la instalación habitual de KRONOS en el PC, la interfaz compilada y Ollama con el modelo configurado. Para revisar la preparación sin iniciar la interfaz, ejecuta `.venv\Scripts\python.exe scripts\kaggle\launch.py --check` desde la raíz del proyecto. El registro de preparación se guarda en `/tmp/kronos/setup.log`.
