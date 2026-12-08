import re

DATE_HINT = re.compile(r"\b(date|datum|geburtsdatum|dob|birthday)\b", re.I)
DATE_PATTERN = re.compile(r"(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})")
ACTION_HINT = re.compile(
    r"\b("
    r"save|reset|cancel|close|apply|submit|generate|export|import|print|"
    r"add|remove|delete|search|edit|new|ok|test|check|open|"
    r"speichern|zurücksetzen|abbrechen|schließen|übernehmen|generieren|"
    r"erstellen|exportieren|importieren|drucken|hinzufügen|entfernen|"
    r"löschen|bearbeiten|suchen|filtern|prüfen|testen|weiter|zurück|"
    r"öffnen|bestätigen|anwenden"
    r")\b",
    re.I,
)
SYMBOLS = {"+", "-", "−", "–", "×", "✕", "⋯", "…", "?", "!"}