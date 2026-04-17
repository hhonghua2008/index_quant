



import os
import sys
import logging
import datetime as dt

from enum import Enum
from logging.handlers import RotatingFileHandler


class Const(Enum):

    ALL = 0
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARN = logging.WARN
    WARNING = WARN
    ERROR = logging.ERROR
    FATAL = logging.FATAL
    CRITICAL = FATAL


    LOGFILE_MAXBYTES = 50 * 1024 * 1024
    LOGFILE_NUM_BACKUP = 10


    RECORD_EXC_INFO = 'exc_info'
    RECORD_EXTRA = 'extra'
    RECORD_STACK_INFO = 'stack_info'


class Formatter(logging.Formatter):


    converter = dt.datetime.fromtimestamp

    def formatTime(self, record, datefmt=None):
        converter = self.converter(record.created)
        if datefmt:
            time_string = converter.strftime(datefmt)
        else:
            time_string = converter.strftime("%Y-%m-%d %H:%M:%S")
            time_string = "%s,%03d" % (time_string, record.msecs)
        return time_string


class AtomLogger(logging.Logger):









    __header = "********************************Welcome To ATOM!!********************************"

    def __init__(self, name=None, level=Const.ALL):
        super(AtomLogger, self).__init__(name=name, level=level.value)
        self.propagate = False

    def get_header(self):
        return self.__header

    def _log(self, level, msg, args, **param_list):



        exc_info = param_list.pop(
            Const.RECORD_EXC_INFO.value) if Const.RECORD_EXC_INFO.value in param_list else None
        extra = param_list.pop(
            Const.RECORD_EXTRA.value) if Const.RECORD_EXTRA.value in param_list else None
        stack_info = param_list.pop(
            Const.RECORD_STACK_INFO.value) if Const.RECORD_STACK_INFO.value in param_list else False

        msg = '|'.join([msg] + ['{}={}'.format(key, val)
            for key, val in param_list.items()])

        sinfo = None
        if logging._srcfile:



            try:
                fn, lno, func, sinfo = self.findCaller(stack_info)
            except ValueError:
                fn, lno, func = "(unknown file)", 0, "(unknown function)"
        else:
            fn, lno, func = "(unkown file)", 0, "(unkown function)"
        if exc_info:
            if isinstance(exc_info, BaseException):
                exc_info = (type(exc_info), exc_info, exc_info.__traceback__)
            elif not isinstance(exc_info, tuple):
                exc_info = sys.exc_info()
        record = self.makeRecord(self.name, level, fn, lno, msg, args,
                exc_info, func, extra, sinfo)

        self.handle(record)

logging.setLoggerClass(AtomLogger)
logging.root = AtomLogger('root', level=Const.ALL)
logging.Logger.root = logging.root
logging.Logger.manager = logging.Manager(logging.Logger.root)


def get_logger(name: str = None):
    return logging.getLogger(name)


def create_logger(
        level: Const = Const.INFO,
        date_format: str = "%Y-%m-%d %H:%M:%S.%f",
        file_path: str = None,
        name: str = None):













    _LOG_LEVEL_LIST = [
        Const.DEBUG,
        Const.INFO,
        Const.WARN,
        Const.WARNING,
        Const.ERROR,
        Const.CRITICAL,
        Const.FATAL]

    if isinstance(level, str):
        level = level.lower()
        for lv in _LOG_LEVEL_LIST:
            if level != lv.name.lower():
                continue
            level = lv
            break

    if level not in _LOG_LEVEL_LIST:
        raise ValueError('Undefined log level')

    logger = logging.getLogger(name)
    formatter = Formatter(
        "%(asctime)s[%(levelname)s]%(filename)s:%(lineno)d %(message)s",
        date_format)
    if file_path is None:
        output_handler = logging.StreamHandler()
    else:
        dir_path = os.path.dirname(file_path)
        if not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok = True)
        output_handler = RotatingFileHandler(
            file_path,
            maxBytes = Const.LOGFILE_MAXBYTES.value,
            backupCount = Const.LOGFILE_NUM_BACKUP.value,
            mode = 'w')
    output_handler.setFormatter(formatter)


    temp_handlers = logger.handlers
    logger.handlers = [output_handler]

    logger.info(logger.get_header())
    logger.handlers += temp_handlers

    output_handler.setLevel(level.value)

    return logger


