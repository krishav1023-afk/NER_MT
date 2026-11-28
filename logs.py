
import logging
import inspect
import copy
import sys
#Logging

COLORS = {
    "DEBUG": "\033[36m",     # Cyan
    "INFO": "\033[32m",      # Green
    "WARNING": "\033[33m",   # Yellow
    "ERROR": "\033[31m",     # Red
    "CRITICAL": "\033[41m",  # Red background
    "RESET": "\033[0m"
}

class ColorFormatter(logging.Formatter):
  def format(self, record):
    colored_record = copy.copy(record)
    color = COLORS.get(colored_record.levelname, "")
    reset = COLORS["RESET"]
    colored_record.levelname = f"{color}{colored_record.levelname}{reset}"
    colored_record.msg = f"{color}{colored_record.msg}{reset}"
    return super().format(colored_record)

class Logs:
    def __init__(self, filename="model.log"):
      self.logger = logging.getLogger("MODEL")
      self.logger.setLevel(logging.DEBUG)
      self.logger.propagate = False

      if self.logger.hasHandlers():
        self.logger.handlers.clear()

      fmt = "%(asctime)s | %(levelname)-8s | %(caller_src)-20s | %(message)s\n"

      file_handler = logging.FileHandler(filename, mode="w")
      file_handler.setFormatter(logging.Formatter(fmt))
      file_handler.setLevel(logging.DEBUG)

      console_handler = logging.StreamHandler(sys.stdout)
      console_handler.setFormatter(ColorFormatter(fmt))
      console_handler.setLevel(logging.DEBUG)

      self.logger.addHandler(file_handler)
      self.logger.addHandler(console_handler)

      # Store references to handlers for easy access
      self.file_handler = file_handler
      self.console_handler = console_handler

    def _get_caller_info(self):

      try:
        stack = inspect.stack()
        frame = stack[2][0]

        func_name = frame.f_code.co_name

        class_name = ""
        if 'self' in frame.f_locals:
          class_name = frame.f_locals['self'].__class__.__name__
        elif 'cls' in frame.f_locals:
          class_name = frame.f_locals['cls'].__name__

        if class_name:
          return f"{class_name}.{func_name}"
        return func_name

      except Exception:
        return "Unknown"
      finally:
          del frame

    def log(self, level, message, console=True, variable=None):
        """
         Logs a message.
         Call: log(level, message, variable=None, console=True)
         level = debug, info, warning, error, critical
         console = True (show in console), False (file only)
        """
        level = level.upper()

        if variable is not None:
          message = f"{message}: {variable}"

        source = self._get_caller_info()
        extra_context = {'caller_src': source}

        # Temporarily remove console handler
        if not console:
          self.logger.removeHandler(self.console_handler)

        if hasattr(self.logger, level.lower()):
          log_method = getattr(self.logger, level.lower())
          log_method(message, extra=extra_context, stacklevel=2)
        else:
          self.logger.error(f"Invalid level: {level}", extra={'caller_src': 'Logger'})

        # re-add console handler if it was removed
        if not console:
          self.logger.addHandler(self.console_handler)



