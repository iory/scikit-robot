#!/usr/bin/env python

import os
import subprocess
import tempfile
import warnings

from lxml import etree


# Default value of the generated macro's ``parent_link`` parameter.
DEFAULT_PARENT_LINK = "world"


def add_prefix_to_name(name):
    """Add prefix to a name if it doesn't already have one.

    Parameters
    ----------
    name : str
        The name to potentially prefix

    Returns
    -------
    str
        Name with "${prefix}" prefix if not already present
    """
    # If name is already a variable (e.g., from a property), don't prefix it.
    if name.startswith("$"):
        return name
    return "${prefix}" + name if not name.startswith("${prefix}") else name


def indent_element(elem, level=1, indent_str="  "):
    """Apply proper indentation to XML elements.

    Parameters
    ----------
    elem : lxml.etree.Element
        XML element to indent
    level : int, optional
        Current indentation level, by default 1
    indent_str : str, optional
        String to use for each indentation level, by default "  "
    """
    i = "\n" + level * indent_str
    if len(elem):
        # Set text content after opening tag (indentation for first child)
        if not elem.text or not elem.text.strip():
            elem.text = i + indent_str

        # Recursively process all child elements
        for child in elem:
            indent_element(child, level + 1, indent_str)

        # Set tail of last child to align parent's closing tag properly
        # This ensures closing tags like </joint> appear at correct position
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = i

    # Set text after closing tag (indentation for next sibling)
    if not elem.tail or not elem.tail.strip():
        elem.tail = i


def find_root_link(input_path):
    """Find the root link in a URDF file.

    The root link is the link that appears as a parent but never as a child
    in any joint. For single-link URDFs, returns the only link.

    Parameters
    ----------
    input_path : str
        Path to the URDF file

    Returns
    -------
    str
        Name of the root link

    Raises
    ------
    ValueError
        If root link cannot be determined
    """
    tree = etree.parse(input_path)
    root = tree.getroot()
    parent_links = set()
    child_links = set()

    # Collect all parent and child links from joints
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is not None:
            parent_links.add(parent.attrib["link"])
        if child is not None:
            child_links.add(child.attrib["link"])

    # Root links are parents that are never children
    root_candidates = parent_links - child_links
    if root_candidates:
        return next(iter(root_candidates))
    else:
        # Handle single-link URDF case
        root_links = root.findall("link")
        if len(root_links) == 1:
            return root_links[0].attrib["name"]
        raise ValueError("Could not determine root link. Check that the URDF contains valid joint definitions.")


def transform_urdf_to_macro(input_path, connector_link, no_prefix, macro_name=None):
    """Transform a URDF file into a Xacro macro with connector joint.

    This function converts a URDF file into a reusable Xacro macro that can be
    attached to other robots via a connector joint. Optionally adds prefixes
    to avoid naming conflicts.

    Parameters
    ----------
    input_path : str
        Path to input URDF or Xacro file
    connector_link : str
        Name of link to connect to parent robot
    no_prefix : bool
        If True, don't add prefixes to element names
    macro_name : str, optional
        Name for the xacro macro. If None, uses the robot name from the URDF.

    Returns
    -------
    tuple[lxml.etree.Element, str]
        Tuple of (xacro_root_element, final_macro_name)

    Warns
    -----
    UserWarning
        If ``connector_link`` has the same name as the default
        ``parent_link`` (``DEFAULT_PARENT_LINK``).  Instantiating the macro
        with that default (and, when prefixed, an empty prefix) makes the
        connector joint join the link to itself.  The output is unchanged;
        pass a different ``parent_link`` or a non-empty prefix when using
        the macro, or rename the root link.
    """
    XACRO_NS = "http://ros.org/wiki/xacro"
    NSMAP = {"xacro": XACRO_NS}

    # Process Xacro files by converting to URDF first
    if input_path.endswith(".xacro"):
        with tempfile.NamedTemporaryFile(suffix=".urdf", delete=False) as tmp:
            tmp_path = tmp.name
            subprocess.run(["xacro", input_path, "-o", tmp_path], check=True)
            tree = etree.parse(tmp_path)
        os.remove(tmp_path)
    else:
        tree = etree.parse(input_path)
    urdf_root = tree.getroot()
    robot_name = urdf_root.attrib.get("name", "robot_macro")

    # Create Xacro root element
    xacro_root = etree.Element("robot", nsmap=NSMAP)
    xacro_root.set("name", robot_name)

    if connector_link == DEFAULT_PARENT_LINK:
        if no_prefix:
            when = "unless parent_link is set to another link"
        else:
            when = ("when the macro is used with an empty prefix and the "
                    "default parent_link")
        warnings.warn(
            "The root link of {} is named '{}', the same as the macro's "
            "default parent_link; {}, the connector joint joins '{}' to "
            "itself and the result is not a valid tree. Rename the root "
            "link or pass a different parent_link/prefix when instantiating "
            "the macro.".format(input_path, connector_link, when,
                                connector_link),
            UserWarning, stacklevel=2)

    # Define macro parameters with default values
    macro_params = [
        "parent_link:={}".format(DEFAULT_PARENT_LINK),
        "xyz:='0 0 0'",
        "rpy:='0 0 0'"
    ]
    if not no_prefix:
        # Provide a default empty string for the prefix.
        macro_params.insert(0, "prefix:=''")

    # Use provided macro_name, otherwise fall back to the robot name
    final_macro_name = macro_name if macro_name else robot_name

    # Create macro element
    macro = etree.Element("{}macro".format("{" + XACRO_NS + "}"))
    macro.set("name", final_macro_name)
    macro.set("params", " ".join(macro_params))
    xacro_root.append(macro)

    # Create connector joint to attach this macro to parent
    connector_joint = etree.Element("joint")
    connector_link_with_prefix = add_prefix_to_name(connector_link) if not no_prefix else connector_link
    connector_joint_name = f"${{parent_link}}_to_{connector_link_with_prefix}_joint"
    connector_joint.set("name", connector_joint_name)
    connector_joint.set("type", "fixed")

    parent_elem = etree.SubElement(connector_joint, "parent")
    parent_elem.set("link", "${parent_link}")

    child_elem = etree.SubElement(connector_joint, "child")
    child_elem.set("link", connector_link_with_prefix)

    # Replace the insert_block with a standard origin tag using parameters
    origin_elem = etree.SubElement(connector_joint, "origin")
    origin_elem.set("xyz", "${xyz}")
    origin_elem.set("rpy", "${rpy}")

    macro.append(connector_joint)

    # Copy all elements from original URDF, adding prefixes if needed
    for elem in urdf_root:
        if not no_prefix:
            # Add prefix to element names
            if "name" in elem.attrib:
                elem.attrib["name"] = add_prefix_to_name(elem.attrib["name"])
            # Update references based on element type
            if elem.tag == "joint":
                # Update joint references
                for sub in elem.findall("parent"):
                    sub.attrib["link"] = add_prefix_to_name(sub.attrib["link"])
                for sub in elem.findall("child"):
                    sub.attrib["link"] = add_prefix_to_name(sub.attrib["link"])
                for sub in elem.findall("mimic"):
                    if "joint" in sub.attrib:
                        sub.attrib["joint"] = add_prefix_to_name(sub.attrib["joint"])
            elif elem.tag == "link":
                # Update material references in visual and collision elements
                for visual in elem.findall("visual"):
                    for material in visual.findall("material"):
                        if "name" in material.attrib:
                            material.attrib["name"] = add_prefix_to_name(material.attrib["name"])
                for collision in elem.findall("collision"):
                    for material in collision.findall("material"):
                        if "name" in material.attrib:
                            material.attrib["name"] = add_prefix_to_name(material.attrib["name"])
            elif elem.tag == "material":
                # Material definitions already have their names prefixed above
                pass
            elif elem.tag == "transmission":
                # Update joint/actuator references inside the transmission
                for sub in elem.findall("joint"):
                    if "name" in sub.attrib:
                        sub.attrib["name"] = add_prefix_to_name(sub.attrib["name"])
                for sub in elem.findall("actuator"):
                    if "name" in sub.attrib:
                        sub.attrib["name"] = add_prefix_to_name(sub.attrib["name"])
            elif elem.tag == "gazebo":
                # <gazebo reference="..."> names a link or joint
                if "reference" in elem.attrib:
                    elem.attrib["reference"] = add_prefix_to_name(elem.attrib["reference"])
        macro.append(elem)

    indent_element(macro, level=1)
    indent_element(xacro_root, level=0)
    xacro_root.tail = None  # Ensure no tail text at the root level

    return xacro_root, final_macro_name


def print_xacro_usage_instructions(output_path, robot_name, no_prefix=False):
    """Print usage instructions for the generated xacro macro.

    Parameters
    ----------
    output_path : str
        Path to the generated xacro file
    robot_name : str
        Name of the robot macro
    no_prefix : bool, optional
        Whether the macro was generated without prefix parameter, by default False
    """
    import os
    output_filename = os.path.basename(output_path)
    print(f"Successfully converted to xacro: {output_path}")

    if no_prefix:
        print(f"""
To use the generated xacro macro in your xacro file, copy and paste the following:

  <xacro:{robot_name}
    parent_link="[specify parent link]">
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </xacro:{robot_name}>
""")
    else:
        print(f"""
To use the generated xacro macro in your file, first include it:
<xacro:include filename="$(find YOUR_PACKAGE)/path/to/{output_filename}" />

Then, instantiate the macro:
<xacro:{robot_name}
  prefix="[your_prefix_]"
  parent_link="[the_link_to_attach_to]"
  xyz="0.0 0.0 0.0"
  rpy="0.0 0.0 0.0" />
""")
