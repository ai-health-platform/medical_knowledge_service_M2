"""ROLE : Point d'entrée Django (commandes : runserver, migrate, test, commandes de gestion du dépôt).

SQUELETTE D'ARCHITECTURE : aucune logique ici. À implémenter par le membre responsable.
"""
#!/usr/bin/env python
import os
import sys


def main():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()