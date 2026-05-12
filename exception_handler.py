from logging_config import logger


# ==========================================
# SAFE EXECUTION FUNCTION
# ==========================================

def safe_execute(function_name, func, *args, **kwargs):
    """
    Execute function safely with exception handling
    and automatic logging.
    """

    try:
        logger.info(f"Starting: {function_name}")

        result = func(*args, **kwargs)

        logger.info(f"Completed successfully: {function_name}")

        return result

    except FileNotFoundError as e:
        logger.error(
            f"[File Not Found] in {function_name}: {str(e)}"
        )

        print(f"ERROR: File not found -> {str(e)}")


    except ValueError as e:
        logger.error(
            f"[Value Error] in {function_name}: {str(e)}"
        )

        print(f"ERROR: Invalid value -> {str(e)}")


    except Exception as e:
        logger.exception(
            f"[Unexpected Error] in {function_name}: {str(e)}"
        )

        print(f"ERROR: Unexpected issue -> {str(e)}")


# ==========================================
# TEST RUN
# ==========================================

if __name__ == "__main__":

    def sample_test():
        x = 10 / 0
        return x

    safe_execute(
        "Sample Exception Test",
        sample_test
    )