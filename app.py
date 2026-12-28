# Configure TensorFlow device visibility BEFORE any model or route imports
from services.tf_device_config import configure_tf_devices
configure_tf_devices()

import os
from flask import Flask
from config import Config
from routes import register_routes
from services.database_service import init_db

def create_app(config_class=Config):
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Initialize directories
    config_class.init_app(app)

    # Initialize Database
    init_db(app)

    # Register blueprints (routes)
    register_routes(app)

    # Register error handlers
    from flask import render_template
    
    @app.errorhandler(404)
    def page_not_found(e):
        return render_template('404.html'), 404
        
    @app.errorhandler(500)
    def internal_server_error(e):
        return render_template('500.html'), 500

    return app

if __name__ == '__main__':
    app = create_app()
    # Disable Flask debug reloader by default to prevent duplicate processes,
    # redundant model loading in memory, and reloader restarts bypassing device configuration.
    use_reloader = os.environ.get('FLASK_USE_RELOADER', 'false').lower() in ('true', '1', 'yes')
    debug = os.environ.get('FLASK_DEBUG', 'true').lower() in ('true', '1', 'yes')
    app.run(host='0.0.0.0', debug=debug, use_reloader=use_reloader, port=5001)
