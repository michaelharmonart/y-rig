"""Animator-facing editor for y-rig secondary motion."""

from __future__ import annotations

from dataclasses import fields, replace
from functools import partial
from typing import TYPE_CHECKING

from maya import OpenMayaUI, cmds
from PySide6 import QtCore, QtWidgets
from shiboken6 import wrapInstance

from yrig.animation.dynamics import collider, manager
from yrig.animation.dynamics.settings import DynamicsSettings

if TYPE_CHECKING:
    from collections.abc import Callable


# These settings change channel ownership or the solver topology. They are
# editable when creating a system, but not on existing registered systems.
_CREATION_ONLY = {"simulate_translate", "simulate_rotate", "pin_root"}
_GROUPS = {
    "Motion": (
        "stiffness",
        "damping",
        "strength",
        "gravity_enabled",
        "gravity_strength",
        "gravity_direction",
    ),
    "Wind": (
        "wind_enabled",
        "wind_strength",
        "wind_direction",
        "wind_turbulence",
        "wind_frequency",
        "wind_noise_strength",
        "wind_noise_frequency",
        "wind_noise_scale",
        "wind_noise_octaves",
        "wind_seed",
    ),
    "Collision": (
        "collision_enabled",
        "collision_radius",
        "collision_friction",
        "collision_segment_enabled",
        "collision_segment_samples",
    ),
    "Advanced": (
        "simulate_translate",
        "simulate_rotate",
        "pin_root",
        "preserve_length",
        "tip_length",
        "tip_axis",
        "substeps",
        "iterations",
    ),
}
_RANGES = {
    "stiffness": (0, 1),
    "damping": (0, 1),
    "strength": (0, 1),
    "collision_friction": (0, 1),
    "wind_turbulence": (0, 1),
    "substeps": (1, 128),
    "iterations": (1, 128),
    "wind_noise_octaves": (1, 8),
    "collision_segment_samples": (0, 64),
    "wind_seed": (-2147483647, 2147483647),
    "tip_length": (0.001, 100000),
}
_LABELS = {
    "strength": "Simulation blend",
    "tip_axis": "Virtual tip local axis",
    "tip_length": "Virtual tip length (cm)",
    "collision_radius": "Particle radius (cm)",
    "pin_root": "Pin root",
    "wind_noise_scale": "Noise spatial scale",
}


def _maya_parent() -> QtWidgets.QWidget | None:
    pointer = OpenMayaUI.MQtUtil.mainWindow()
    return wrapInstance(int(pointer), QtWidgets.QWidget) if pointer else None


def _button(text: str, callback: Callable) -> QtWidgets.QPushButton:
    button = QtWidgets.QPushButton(text)
    button.clicked.connect(callback)  # type:ignore
    return button


class SettingsEditor(QtWidgets.QWidget):
    """Build editors from the actual settings dataclass, including new fields."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._editors: dict[str, QtWidgets.QWidget | tuple] = {}
        self._settings = DynamicsSettings()
        self._creating = False
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QtWidgets.QTabWidget()
        layout.addWidget(self.tabs)
        defaults = DynamicsSettings()
        names = {field.name for field in fields(defaults)}
        grouped = set()
        groups = dict(_GROUPS)
        for keys in groups.values():
            grouped.update(keys)
        extra = tuple(field.name for field in fields(defaults) if field.name not in grouped)
        if extra:
            groups["Other"] = extra
        for title, keys in groups.items():
            page = QtWidgets.QWidget()
            form = QtWidgets.QFormLayout(page)
            form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)  # type:ignore
            for key in keys:
                if key not in names:
                    continue
                value = getattr(defaults, key)
                editor = self._make_editor(key, value)
                if editor is not None:
                    form.addRow(_LABELS.get(key, key.replace("_", " ").capitalize()), editor)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QtWidgets.QFrame.NoFrame)  # type:ignore
            scroll.setWidget(page)
            self.tabs.addTab(scroll, title)
        self.load(defaults, creating=True)

    def _make_editor(self, key: str, value: object) -> QtWidgets.QWidget | None:
        if isinstance(value, bool):
            editor = QtWidgets.QCheckBox()
        elif isinstance(value, int):
            editor = QtWidgets.QSpinBox()
            low, high = _RANGES.get(key, (0, 100000))
            editor.setRange(int(low), int(high))
        elif isinstance(value, float):
            editor = QtWidgets.QDoubleSpinBox()
            editor.setDecimals(4)
            editor.setSingleStep(0.05)
            editor.setRange(*_RANGES.get(key, (0, 100000)))
        elif isinstance(value, (tuple, list)) and len(value) == 3:
            editor = QtWidgets.QWidget()
            row = QtWidgets.QHBoxLayout(editor)
            row.setContentsMargins(0, 0, 0, 0)
            boxes = []
            for axis in "XYZ":
                box = QtWidgets.QDoubleSpinBox()
                box.setRange(-100000, 100000)
                box.setDecimals(4)
                box.setSingleStep(0.1)
                box.setPrefix(f"{axis} ")
                row.addWidget(box)
                boxes.append(box)
            self._editors[key] = tuple(boxes)
            return editor
        else:
            return None
        self._editors[key] = editor
        return editor

    def load(self, settings: DynamicsSettings, *, creating: bool = False) -> None:
        self._settings = settings
        self._creating = creating
        for key, editor in self._editors.items():
            value = getattr(settings, key)
            if isinstance(editor, tuple):
                for box, component in zip(editor, value, strict=True):
                    box.setValue(component)
            elif isinstance(editor, QtWidgets.QCheckBox):
                editor.setChecked(value)
            else:
                editor.setValue(value)  # type:ignore
            if not isinstance(editor, tuple):
                editor.setEnabled(creating or key not in _CREATION_ONLY)
                if key in _CREATION_ONLY:
                    editor.setToolTip(
                        "Set at creation time; recreate the system to change channel ownership."
                    )

    def value(self) -> DynamicsSettings:
        changes = {}
        for key, editor in self._editors.items():
            if not self._creating and key in _CREATION_ONLY:
                continue
            if isinstance(editor, tuple):
                changes[key] = tuple(box.value() for box in editor)
            elif isinstance(editor, QtWidgets.QCheckBox):
                changes[key] = editor.isChecked()
            else:
                changes[key] = editor.value()  # type:ignore
        return replace(self._settings, **changes)


class DynamicsEditor(QtWidgets.QDialog):
    """Persistent scene systems and colliders, with explicit simulation actions."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent or _maya_parent())
        self.setObjectName("yrigDynamicsEditor")
        self.setWindowTitle("y-rig | Dynamics Editor")
        self.setWindowFlags(self.windowFlags() | QtCore.Qt.Window)  # type:ignore
        self.resize(650, 660)
        self._node: str | None = None
        self._creating = False
        root = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("Secondary Motion")
        title.setStyleSheet("font-size: 19px; font-weight: bold;")
        root.addWidget(title)
        self.pages = QtWidgets.QTabWidget()
        root.addWidget(self.pages, 1)
        self._build_systems()
        self._build_colliders()
        range_row = QtWidgets.QHBoxLayout()
        self.use_playback = QtWidgets.QCheckBox("Use playback range")
        self.use_playback.setChecked(True)
        self.start = QtWidgets.QSpinBox()
        self.end = QtWidgets.QSpinBox()
        for box in (self.start, self.end):
            box.setRange(-1000000, 1000000)
            box.setEnabled(False)
        self.start.setValue(int(cmds.playbackOptions(query=True, minTime=True)))
        self.end.setValue(int(cmds.playbackOptions(query=True, maxTime=True)))
        self.use_playback.toggled.connect(lambda enabled: self.start.setEnabled(not enabled))  # type:ignore
        self.use_playback.toggled.connect(lambda enabled: self.end.setEnabled(not enabled))  # type:ignore
        for widget in (
            self.use_playback,
            QtWidgets.QLabel("Start"),
            self.start,
            QtWidgets.QLabel("End"),
            self.end,
        ):
            range_row.addWidget(widget)
        root.addLayout(range_row)
        actions = QtWidgets.QHBoxLayout()
        actions.addWidget(
            _button("Re-simulate all (saved settings)", partial(self._run, self._simulate_all))
        )
        actions.addWidget(_button("Refresh scene", partial(self._run, self.refresh)))
        root.addLayout(actions)
        self.status = QtWidgets.QLabel("Ready")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.refresh()

    def _build_systems(self) -> None:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.systems = QtWidgets.QListWidget()
        self.systems.setMaximumHeight(145)
        self.systems.currentItemChanged.connect(self._system_changed)  # type:ignore
        layout.addWidget(self.systems)
        row = QtWidgets.QHBoxLayout()
        for text, callback in (
            ("New from selection", self._new),
            ("Find selected", self._find_selected),
            ("Select controls", self._select_controls),
            ("Delete", self._delete),
        ):
            row.addWidget(_button(text, partial(self._run, callback)))
        layout.addLayout(row)
        self.name = QtWidgets.QLineEdit("dynamics")
        self.name.setPlaceholderText("System name")
        layout.addWidget(self.name)
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.editor = SettingsEditor()
        layout.addWidget(self.editor, 1)
        self.apply_button = _button("Apply & re-simulate", partial(self._run, self._apply))
        layout.addWidget(self.apply_button)
        self.pages.addTab(page, "Dynamic systems")

    def _build_colliders(self) -> None:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        self.colliders = QtWidgets.QListWidget()
        self.colliders.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)  # type:ignore
        layout.addWidget(self.colliders, 1)
        form = QtWidgets.QFormLayout()
        self.collider_name = QtWidgets.QLineEdit("collider")
        self.collider_type = QtWidgets.QComboBox()
        self.collider_type.addItems(["sphere", "capsule", "plane"])
        self.radius = QtWidgets.QDoubleSpinBox()
        self.height = QtWidgets.QDoubleSpinBox()  # type:ignore
        for box, value in ((self.radius, 5.0), (self.height, 10.0)):
            box.setRange(0, 100000)
            box.setValue(value)
        self.attach = QtWidgets.QCheckBox("Parent to selected transform")
        self.attach.setChecked(True)
        form.addRow("Name", self.collider_name)
        form.addRow("Type", self.collider_type)
        form.addRow("Radius (cm)", self.radius)
        form.addRow("Height (center to center)", self.height)
        form.addRow(self.attach)
        layout.addLayout(form)
        layout.addWidget(_button("Create collider", partial(self._run, self._create_collider)))
        row = QtWidgets.QHBoxLayout()
        for text, callback in (
            ("Select in Maya", self._select_colliders),
            ("Delete selected", self._delete_colliders),
            ("Rebuild displays", self._rebuild),
        ):
            row.addWidget(_button(text, partial(self._run, callback)))
        layout.addLayout(row)
        hint = QtWidgets.QLabel(
            "Select a collider to edit its radius, height, type and enabled state in Maya's Channel Box. Re-simulate after editing."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.pages.addTab(page, "Colliders")

    def _run(self, callback: Callable, *_args: object) -> None:
        self.setEnabled(False)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)  # type:ignore
        try:
            callback()
        except Exception as exc:
            self.status.setText(f"Failed: {exc}")
            cmds.warning(f"Dynamics Editor: {exc}")
            QtWidgets.QMessageBox.warning(
                self,
                "Dynamics Editor",
                f"{exc}\n\nIf a simulation failed after changing the scene, inspect it and use Maya Undo if needed.",
            )
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.setEnabled(True)

    def _range(self) -> dict[str, int]:
        if self.use_playback.isChecked():
            return {}
        if self.end.value() < self.start.value():
            raise ValueError("End frame must be at or after start frame.")
        return {"start": self.start.value(), "end": self.end.value()}

    def refresh(self, selected: str | None = None) -> None:
        wanted = selected or self._node
        self.systems.blockSignals(True)
        self.systems.clear()
        for node in manager.get_dynamic_chains():
            self.systems.addItem(node)
        items = self.systems.findItems(wanted or "", QtCore.Qt.MatchExactly)  # type:ignore
        if items:
            self.systems.setCurrentItem(items[0])
        elif self.systems.count():
            self.systems.setCurrentRow(0)
        self.systems.blockSignals(False)
        self._system_changed(self.systems.currentItem(), None)
        self.colliders.clear()
        self.colliders.addItems(collider.get_colliders())
        self.status.setText(
            f"{self.systems.count()} dynamic systems · {self.colliders.count()} colliders"
        )

    def _system_changed(self, current: QtWidgets.QListWidgetItem | None, _previous: object) -> None:
        self._creating = False
        self._node = current.text() if current else None
        self.name.setEnabled(False)
        self.editor.setEnabled(bool(self._node))
        self.apply_button.setEnabled(bool(self._node))
        self.apply_button.setText("Apply & re-simulate")
        if self._node:
            try:
                self.editor.load(manager.get_settings(self._node))
                self.name.setText(self._node)
                self.info.setText("Editing saved settings. Apply to update the simulation.")
            except Exception as exc:
                self.info.setText(str(exc))
                self.apply_button.setEnabled(False)
        else:
            self.info.setText("Select controls in Maya, then choose New from selection.")

    def _new(self) -> None:
        selection = cmds.ls(selection=True, long=True) or []
        if not selection:
            raise ValueError("Select one control or an ordered root-to-tip chain.")
        self._pending = [node for node in selection if cmds.objectType(node, isAType="transform")]
        if len(self._pending) != len(selection):
            raise ValueError("Select transforms or joints only.")
        self._creating = True
        self._node = None
        self.systems.blockSignals(True)
        self.systems.clearSelection()
        self.systems.setCurrentRow(-1)
        self.systems.blockSignals(False)
        self.name.setEnabled(True)
        self.name.setText("dynamics")
        self.editor.setEnabled(True)
        self.editor.load(DynamicsSettings(), creating=True)
        self.apply_button.setEnabled(True)
        self.apply_button.setText("Create & simulate")
        self.info.setText(
            f"Creating from {len(self._pending)} selected control(s). Check Motion and Advanced settings before creating."
        )

    def _apply(self) -> None:
        frame_range = self._range()
        settings = self.editor.value()
        if self._creating:
            name = self.name.text().strip()
            if not name or not name.replace("_", "").isalnum() or name[0].isdigit():
                raise ValueError(
                    "Use a name containing letters, digits and underscores, starting with a letter or underscore."
                )
            if not all(cmds.objExists(node) for node in self._pending):
                raise ValueError("A selected control no longer exists. Start creation again.")
            if not settings.simulate_translate and not settings.simulate_rotate:
                raise ValueError("Enable translation or rotation.")
            if settings.simulate_translate and settings.pin_root:
                raise ValueError("Disable Pin root to simulate translation.")
            if len(self._pending) > 1 and settings.simulate_translate:
                raise ValueError(
                    "This editor enables translation only for single-control systems for now."
                )
            # Reject overlapping systems and channels that the manager would own.
            registered = set()
            for existing in manager.get_dynamic_chains():
                registered.update(manager._get_messages(existing, "sources"))
            if registered.intersection(self._pending):
                raise ValueError("A selected control already belongs to a dynamic system.")
            for source in self._pending:
                for channel, enabled in (
                    ("rotate", settings.simulate_rotate),
                    ("translate", settings.simulate_translate),
                ):
                    if enabled:
                        for axis in "XYZ":
                            plug = f"{source}.{channel}{axis}"
                            if not cmds.getAttr(plug, settable=True) or cmds.listConnections(
                                plug, source=True, destination=False
                            ):
                                raise ValueError(
                                    f"Channel must be unlocked and unconnected: {plug}"
                                )
            node = manager.create_dynamic_chain(
                transforms=self._pending, name=name, settings=settings, simulate=False
            )
        elif self._node:
            node = self._node
            manager.set_settings(node, settings)
        else:
            return
        manager.resimulate(node, **frame_range)
        self.refresh(node)
        self.status.setText(f"Simulated {node}")

    def _simulate_all(self) -> None:
        manager.resimulate_all(**self._range())  # type:ignore
        self.status.setText("Re-simulation complete (saved settings).")

    def _find_selected(self) -> None:
        nodes = manager.get_selected_dynamic_chains()
        if not nodes:
            raise ValueError("No registered system found in Maya selection.")
        self.refresh(nodes[0])

    def _select_controls(self) -> None:
        if self._node:
            cmds.select(manager._get_messages(self._node, "sources"), replace=True)  # type:ignore

    def _delete(self) -> None:
        if not self._node:
            return
        if (
            QtWidgets.QMessageBox.question(
                self, "Delete system", f"Delete {self._node} and restore its source controls?"
            )
            == QtWidgets.QMessageBox.Yes  # type:ignore
        ):
            manager.delete_dynamic_chain(self._node)
            self._node = None
            self.refresh()

    def _create_collider(self) -> None:
        parent = None
        if self.attach.isChecked():
            selected = cmds.ls(selection=True, long=True) or []
            if len(selected) != 1 or not cmds.objectType(selected[0], isAType="transform"):
                raise ValueError("Select exactly one parent transform, or disable parenting.")
            parent = selected[0]
        node = collider.create_collider(
            name=self.collider_name.text().strip() or "collider",
            collider_type=self.collider_type.currentText(),
            radius=self.radius.value(),
            height=self.height.value(),  # type:ignore
            parent=parent,
            transform=parent,
        )
        cmds.select(node, replace=True)
        self.refresh()
        self.status.setText(f"Created {node}. Re-simulate to update collisions.")

    def _select_colliders(self) -> None:
        nodes = [item.text() for item in self.colliders.selectedItems()]
        if nodes:
            cmds.select(nodes, replace=True)  # type:ignore

    def _delete_colliders(self) -> None:
        nodes = [item.text() for item in self.colliders.selectedItems()]
        if (
            nodes
            and QtWidgets.QMessageBox.question(
                self, "Delete colliders", f"Delete {len(nodes)} collider(s)?"
            )
            == QtWidgets.QMessageBox.Yes  # type:ignore
        ):
            for node in nodes:
                collider.delete_collider(node)
            self.refresh()

    def _rebuild(self) -> None:
        collider.rebuild_collider_displays()
        self.refresh()


_WINDOW: DynamicsEditor | None = None


def show() -> DynamicsEditor:
    """Open one instance of the editor in Maya."""
    global _WINDOW
    if _WINDOW is not None:
        _WINDOW.close()
        _WINDOW.deleteLater()
    _WINDOW = DynamicsEditor()
    _WINDOW.show()
    _WINDOW.raise_()
    return _WINDOW
