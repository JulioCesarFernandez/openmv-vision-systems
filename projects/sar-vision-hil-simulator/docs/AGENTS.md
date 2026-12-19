# Entorno y Restricciones Operativas

## Sistema Operativo
- **Distro:** Void Linux (sin systemd; usa `runit` para servicios y `xbps-query` / `xbps-install` para gestión de paquetes).
- **Librería C:** Verifica si el entorno es `glibc` o `musl` (`ldd --version`) antes de descargar binarios precompilados o wheels de Python.
- **Entorno Python:** Trabaja siempre dentro de un entorno virtual local (`./.venv`). Si no existe, créalo con `python3 -m venv .venv` e instala dependencias ahí, nunca a nivel global ni con `--user`.

## Regla Estricta de Rutas (Sandbox)
- **Directorio permitido:** Únicamente el directorio de trabajo actual (`./`) y sus subdirectorios.
- **Prohibiciones:** No leas, escribas, modifiques ni elimines archivos fuera de `./`. No uses rutas relativas con `../` ni rutas absolutas hacia `/home`, `/etc`, `/var` o `/tmp`.
- Todos los artefactos, scripts, datos descargados y logs deben quedar dentro de `./`.

## Modo de Ejecución
- Resuelve el problema de principio a fin de forma autónoma sin solicitar confirmación intermedia.
- Puedes ejecutar scripts de Python, comandos de diagnóstico de solo lectura del sistema y consultas a internet para resolver errores o obtener datos.
