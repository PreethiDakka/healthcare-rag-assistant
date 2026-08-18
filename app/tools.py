import ollama


def calculate_bmi(weight_kg, height_m):
    """
    Calculate BMI from weight in kilograms
    and height in meters.
    """

    if weight_kg <= 0:
        raise ValueError("Weight must be greater than zero.")

    if height_m <= 0:
        raise ValueError("Height must be greater than zero.")

    bmi = weight_kg / (height_m ** 2)

    return round(bmi, 2)


def convert_weight(value, from_unit, to_unit):
    """
    Convert weight between kilograms and pounds.
    """

    from_unit = from_unit.lower()
    to_unit = to_unit.lower()

    if from_unit == to_unit:
        return round(value, 2)

    # Kilograms to pounds
    if from_unit in ["kg", "kilogram", "kilograms"] and \
       to_unit in ["lb", "lbs", "pound", "pounds"]:

        return round(value * 2.20462, 2)

    # Pounds to kilograms
    if from_unit in ["lb", "lbs", "pound", "pounds"] and \
       to_unit in ["kg", "kilogram", "kilograms"]:

        return round(value / 2.20462, 2)

    raise ValueError(
        "Unsupported weight conversion."
    )


def convert_height(value, from_unit, to_unit):
    """
    Convert height between centimeters and meters.
    """

    from_unit = from_unit.lower()
    to_unit = to_unit.lower()

    if from_unit == to_unit:
        return round(value, 2)

    # Centimeters to meters
    if from_unit in ["cm", "centimeter", "centimeters"] and \
       to_unit in ["m", "meter", "meters"]:

        return round(value / 100, 2)

    # Meters to centimeters
    if from_unit in ["m", "meter", "meters"] and \
       to_unit in ["cm", "centimeter", "centimeters"]:

        return round(value * 100, 2)

    raise ValueError(
        "Unsupported height conversion."
    )


# Describe tools to the LLM
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate_bmi",
            "description": (
                "Calculate BMI using weight in kilograms "
                "and height in meters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "weight_kg": {
                        "type": "number",
                        "description": "Weight in kilograms."
                    },
                    "height_m": {
                        "type": "number",
                        "description": "Height in meters."
                    }
                },
                "required": [
                    "weight_kg",
                    "height_m"
                ]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_weight",
            "description": (
                "Convert weight between kilograms and pounds."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "The weight value to convert."
                    },
                    "from_unit": {
                        "type": "string",
                        "description": (
                            "Original unit: kg or lb."
                        )
                    },
                    "to_unit": {
                        "type": "string",
                        "description": (
                            "Target unit: kg or lb."
                        )
                    }
                },
                "required": [
                    "value",
                    "from_unit",
                    "to_unit"
                ]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_height",
            "description": (
                "Convert height between centimeters and meters."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "description": "The height value to convert."
                    },
                    "from_unit": {
                        "type": "string",
                        "description": (
                            "Original unit: cm or m."
                        )
                    },
                    "to_unit": {
                        "type": "string",
                        "description": (
                            "Target unit: cm or m."
                        )
                    }
                },
                "required": [
                    "value",
                    "from_unit",
                    "to_unit"
                ]
            }
        }
    }
]


def run_tool(tool_call):
    """
    Execute the requested tool.
    """

    function_name = tool_call.function.name
    arguments = tool_call.function.arguments

    if function_name == "calculate_bmi":

        return calculate_bmi(
            weight_kg=float(arguments["weight_kg"]),
            height_m=float(arguments["height_m"])
        )

    elif function_name == "convert_weight":

        return convert_weight(
            value=float(arguments["value"]),
            from_unit=arguments["from_unit"],
            to_unit=arguments["to_unit"]
        )

    elif function_name == "convert_height":

        return convert_height(
            value=float(arguments["value"]),
            from_unit=arguments["from_unit"],
            to_unit=arguments["to_unit"]
        )

    raise ValueError(
        f"Unknown tool: {function_name}"
    )


if __name__ == "__main__":

    question = (
    "Calculate BMI if a person weighs 70 kg "
    "and is 1.75 meters tall."
)

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": question
            }
        ],
        tools=tools
    )

    print("\nInitial LLM Response:")
    print(response.message)

    if response.message.tool_calls:

        tool_call = response.message.tool_calls[0]

        print("\nTool requested:")
        print(tool_call.function.name)

        print("\nTool arguments:")
        print(tool_call.function.arguments)

        tool_result = run_tool(tool_call)

        print("\nTool result:")
        print(tool_result)

        messages = [
            {
                "role": "user",
                "content": question
            },
            response.message
        ]

        messages.append(
            {
                "role": "tool",
                "tool_name": tool_call.function.name,
                "content": str(tool_result)
            }
        )

        final_response = ollama.chat(
            model="llama3.2:3b",
            messages=messages,
            tools=tools
        )

        print("\nFinal LLM Response:")
        print(final_response.message.content)

    else:

        print("\nThe model did not request a tool.")
        print(response.message.content)