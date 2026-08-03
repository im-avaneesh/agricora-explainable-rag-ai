# Development Rules

## General

-   Use Python + Flask only.
-   Keep code modular.
-   Do not rewrite working code unless necessary.

## Architecture

-   Keep routes, services, models, and utilities separate.
-   Do not place all logic in `app.py`.
-   Use `config.py` for configuration.

## Dataset

-   Never hardcode class names.
-   Discover classes dynamically.
-   Never download datasets automatically.

## Coding

-   Write reusable functions.
-   Handle exceptions gracefully.
-   Use meaningful variable names.
-   Avoid duplicate code.

## UI

-   Use Bootstrap 5.
-   Responsive layout.
-   Keep design clean and consistent.

## ML

-   Use TensorFlow/Keras.
-   Generate Grad-CAM after prediction.
-   Return Top-3 predictions.

## Database

-   Use SQLite.
-   Store prediction history.

## Reports

-   Generate PDF after successful prediction.

End of Rules
