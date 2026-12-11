"""Execute notebook cells in an in-process IPython shell, preserving actual outputs."""
import base64
import sys
from pathlib import Path
import nbformat as n
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

path=Path(sys.argv[1])
nb=n.read(path,4)
ip=InteractiveShell.instance()
for number,cell in enumerate((c for c in nb.cells if c.cell_type=="code"),1):
    with capture_output() as cap:
        result=ip.run_cell(cell.source)
    if not result.success:
        print(cap.stdout,cap.stderr)
        result.raise_error()
    cell.execution_count=number
    cell.outputs=[]
    if cap.stdout: cell.outputs.append(n.v4.new_output("stream",name="stdout",text=cap.stdout))
    if cap.stderr: cell.outputs.append(n.v4.new_output("stream",name="stderr",text=cap.stderr))
    for event in cap.outputs:
        data={k:base64.b64encode(v).decode() if isinstance(v,bytes) else v for k,v in event.data.items()}
        cell.outputs.append(n.v4.new_output("display_data",data=data,metadata=event.metadata or {}))
n.validate(nb)
n.write(nb,path)
print(path)
