from configs.configs import Configuration
import our_utils as our_utils
from models.OurMethod import OurMethod
import os
from pathlib import Path


def main():
    args = our_utils.parse_arguments()
    dir_script = os.path.dirname(Path(__file__).resolve())
    current_working_directory = Path.cwd()
    configs = Configuration(args=args, dir_script=dir_script, current_working_directory=current_working_directory)
    
    our_utils.set_seed(configs.seed)
    
    our_method_object = OurMethod(configs=configs)
    
    our_method_object.forward()
        
    configs.logger.info('The process in finished!')
    

if __name__ == "__main__":
    main()
